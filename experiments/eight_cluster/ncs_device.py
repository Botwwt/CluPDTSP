"""Keep native NCS masks and constructive route state on the GPU."""

from hashlib import sha256
from pathlib import Path
from shutil import copytree


EXPECTED = {
    "nets/graph_layers.py": "cb65e2d4a63625b0870ba6c315eb930220010bcd59b07a96a9d5447bebe3952e",
    "nets/actor_network.py": "ef5d4aa87a01331b81144acae3a318b8e79d33e892fcde009d2c768e2e22826c",
    "agent/ppo.py": "6fe77b740704c7c9ae2a43ea0f22d59d951a50f771039886f82bb5b56c574dfc",
    "problems/problem_pdp.py": "53f35cb7d622ae04bb4d973e576561ded404a66f1d8a58a8368600912b7e7fe6",
}


def replace_once(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError(f"Unexpected NCS implementation around {old!r}")
    return source.replace(old, new)


def prepare_upstream(upstream, destination):
    source = Path(upstream) / "PDP-NCS"
    source_text = {}
    for name, expected in EXPECTED.items():
        contents = (source / name).read_bytes()
        if sha256(contents).hexdigest() != expected:
            raise ValueError(f"Unexpected native NCS source hash: {name}")
        source_text[name] = contents.decode("utf-8").replace("\r\n", "\n")

    graph = source_text["nets/graph_layers.py"]
    graph = replace_once(graph, ".expand(batch_size, graph_size_plus1, graph_size_plus1)\n            .cpu()",
                         ".expand(batch_size, graph_size_plus1, graph_size_plus1)")
    graph = replace_once(graph, "action_reinsertion_table[mask_table] = -1e20",
                         "action_reinsertion_table.masked_fill_(mask_table, -1e20)")
    graph = replace_once(graph, "action_reinsertion_table_random[mask_table] = -1e20",
                         "action_reinsertion_table_random.masked_fill_(mask_table, -1e20)")
    graph = replace_once(graph, """        position_emb_new = (
            self.pattern.expand(batch_size, seq_length, embedding_dim)
            .clone()
            .to(solution.device)
        )

        # get index according to the solutions""", """        self.pattern = self.pattern.to(solution.device)
        position_emb_new = self.pattern.expand(batch_size, seq_length, embedding_dim)

        if not calc_stacks:
            order = torch.arange(seq_length, device=solution.device).expand_as(solution)
            visit_index = torch.empty_like(solution).scatter_(1, PDP.direct_solution(solution), order)
            index = visit_index.unsqueeze(-1).expand(batch_size, seq_length, embedding_dim)
            return position_emb_new.gather(1, index), visit_index, None

        # get index according to the solutions""")

    prefix, declaration, decoder = graph.partition("class ConstructDecoder(nn.Module):")
    decoder = replace_once(decoder, "        temperature: float,\n    ) -> Tuple[torch.Tensor, torch.Tensor]:",
                           "        temperature: float,\n        last_step: torch.Tensor,\n"
                           "    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:")
    decoder = replace_once(decoder, "arange = torch.arange(batch_size)\n\n        last_step = torch.argwhere(part_sol == 0)[:, 1]",
                           "arange = torch.arange(batch_size, device=h_fea.device)")
    decoder = replace_once(decoder, "uc[mask] = -1e20\n\n        prob = F.softmax(uc, dim=-1)",
                           "uc.masked_fill_(mask, -1e20)")
    decoder = replace_once(decoder, "if direct_fixed_sol is None:\n            if self.type_select",
                           "if direct_fixed_sol is None:\n            prob = F.softmax(uc, dim=-1)\n            if self.type_select")
    decoder = replace_once(decoder, """        index_in = (next_node <= half_size) & (next_node > 0)
        index_out = (next_node > half_size) & (next_node > 0)
        if index_in.any():
            stack[index_in, next_node[index_in]] = step + 1
        if index_out.any():
            stack[index_out, next_node[index_out] - half_size] = -1

        return part_sol, sel_log_p""", """        is_delivery = next_node > half_size
        request = torch.where(is_delivery, next_node - half_size, next_node)
        next_value = torch.where(is_delivery, -1.0, float(step + 1)).to(stack.dtype)
        stack[arange, request] = torch.where(next_node > 0, next_value, stack[arange, request])

        return part_sol, sel_log_p, next_node""")
    decoder = replace_once(decoder, """            wait_to_pick = torch.argwhere(stack < 0)
            wait_to_pick[:, 1] += half_size
            mask[wait_to_pick[:, 0], wait_to_pick[:, 1]] = True""",
                           "            mask[:, half_size + 1 :] |= stack[:, 1:] < 0")
    graph = prefix + declaration + decoder

    actor = source_text["nets/actor_network.py"]
    actor = replace_once(actor, """        log_ll_list = []
        for step in range(graph_size_plus1 - 1):
            cur_sol, log_p = self.decoder(""", """        log_ll_list = []
        last_step = torch.zeros(batch_size, dtype=torch.long, device=h_fea.device)
        for step in range(graph_size_plus1 - 1):
            cur_sol, log_p, last_step = self.decoder(""")
    actor = replace_once(actor, "                temperature,\n            )\n            log_ll_list.append",
                         "                temperature,\n                last_step,\n            )\n            log_ll_list.append")

    ppo = source_text["agent/ppo.py"]
    ppo = replace_once(ppo, "require_entropy=True,", "require_entropy=not opts.no_tb,", count=2)
    for indentation in (12, 20):
        indent = " " * indentation
        ppo = replace_once(ppo, f"\n{indent}entropy_list.append(entro_p.detach().cpu())",
                           f"\n{indent}if not opts.no_tb:\n{indent}    entropy_list.append(entro_p.detach().cpu())")
    ppo = replace_once(ppo, "entropy = torch.stack(entropy_list).view(-1)",
                       "entropy = torch.stack(entropy_list).view(-1) if not opts.no_tb else None")

    problem = source_text["problems/problem_pdp.py"]
    problem = replace_once(problem, """        batch_size, seq_length = solution.size()
        arange = torch.arange(batch_size)
        visit_index = torch.zeros((batch_size, seq_length), device=solution.device)
        pre = torch.zeros((batch_size), device=solution.device).long()

        for i in range(seq_length):
            current_nodes = solution[arange, pre]  # (batch_size,)
            visit_index[arange, current_nodes] = i + 1
            pre = current_nodes

        visit_index = (visit_index % seq_length).long()
        return visit_index.argsort()""", """        seq_length = solution.size(1)
        offsets = torch.arange(seq_length, device=solution.device)
        route = torch.zeros_like(solution)
        jump = solution
        bits = (seq_length - 1).bit_length()
        for bit in range(bits):
            selected = (offsets & (1 << bit)) != 0
            route = torch.where(selected, jump.gather(1, route), route)
            if bit + 1 < bits:
                jump = jump.gather(1, jump)
        return route""")

    destination = Path(destination)
    patched = destination / "PDP-NCS"
    copytree(source, patched, ignore=lambda _, names: {name for name in names if name in {".git", "__pycache__"}})
    (patched / "nets/graph_layers.py").write_text(graph, encoding="utf-8", newline="\n")
    (patched / "nets/actor_network.py").write_text(actor, encoding="utf-8", newline="\n")
    (patched / "agent/ppo.py").write_text(ppo, encoding="utf-8", newline="\n")
    (patched / "problems/problem_pdp.py").write_text(problem, encoding="utf-8", newline="\n")
    return destination
