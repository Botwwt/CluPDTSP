"""Keep precedence masks and route positions on the device for native N2S."""

from hashlib import sha256

from ncs_device import replace_once


GRAPH_LAYERS_SHA256 = "eb3cccf3c112ac0225d0aa1fc5a6d1b8863953f95e3cf034293389f57f35969a"


def graph_layers(path):
    contents = path.read_bytes()
    if sha256(contents).hexdigest() != GRAPH_LAYERS_SHA256:
        raise ValueError(f"Unexpected native N2S source hash: {path}")
    source = contents.decode("utf-8").replace("\r\n", "\n")
    source = replace_once(source, "expand(bs, gs, gs).cpu()", "expand(bs, gs, gs)")
    for scores in ("action_reinsertion_table", "action_reinsertion_table_random"):
        source = replace_once(source, f"{scores}[mask_table] = -1e20",
                              f"{scores}.masked_fill_(mask_table, -1e20)")
    return replace_once(
        source,
        "         # expand for every batch\n         position_enc_new = "
        "self.pattern.expand(batch_size, seq_length, embedding_dim).clone().to(solutions.device)",
        """         if not clac_stacks:
             self.pattern = self.pattern.to(solutions.device)
             offsets = torch.arange(seq_length, device=solutions.device)
             route = torch.zeros_like(solutions)
             successors = solutions
             bits = (seq_length - 1).bit_length()
             for bit in range(bits):
                 use_jump = (offsets & (1 << bit)) != 0
                 route = torch.where(use_jump, successors.gather(1, route), route)
                 if bit + 1 < bits:
                     successors = successors.gather(1, successors)
             steps = torch.where(offsets == 0, seq_length, offsets).expand_as(solutions)
             visited_time = torch.empty_like(solutions).scatter_(1, route, steps)
             indices = (visited_time % seq_length).unsqueeze(-1).expand(batch_size, seq_length, embedding_dim)
             pattern = self.pattern.expand(batch_size, seq_length, embedding_dim)
             return pattern.gather(1, indices), visited_time, None

         position_enc_new = self.pattern.expand(batch_size, seq_length, embedding_dim).clone().to(solutions.device)""",
    )
