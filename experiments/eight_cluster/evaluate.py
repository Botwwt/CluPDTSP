"""Run nested construction or native improvement budgets and audit every winning route."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
from shutil import copytree, ignore_patterns
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from benchmark import CONSTRUCTORS, CONSTRUCTOR_BUDGETS, PUBLIC, SEARCH_BUDGETS, digest, load_test
from construction import route_lengths
from instances import instance_hash, isotropic_normalize, valid_length
from neural import hardware, sync
from policy_rollout import rollout
from train import make_constructor


BATCH = 8
CHUNK = 1280
WARMUPS = 3
EVALUATION_SEED = 4931807


def prepare_search_source(upstream, destination, method, native_device_path=False):
    name = f"PDP-{method}"
    source = upstream / name
    target = destination / name
    if native_device_path and method == "NCS":
        from ncs_device import prepare_upstream

        prepare_upstream(upstream, destination)
    else:
        copytree(source, target, ignore=ignore_patterns(".git", "__pycache__"))
    layers = target / "nets/graph_layers.py"
    if native_device_path and method == "N2S":
        from n2s_device import graph_layers

        text = graph_layers(layers)
    else:
        text = layers.read_text(encoding="utf-8")
    if method == "NCS":
        edits = (
            (
                ").squeeze()\n        return compatibility  # (batch_size, graph_size+1, graph_size+1)",
                ").squeeze(-1)\n        return compatibility  # (batch_size, graph_size+1, graph_size+1)",
            ),
            (
                "self.compater_removal(h_hat, solution, selection_recent).squeeze()",
                "self.compater_removal(h_hat, solution, selection_recent).reshape(batch_size, half_pos)",
            ),
        )
    else:
        edits = (
            (
                "compatibility_delivery_post),-1)).squeeze()",
                "compatibility_delivery_post),-1)).squeeze(-1)",
            ),
            (
                "self.compater_removal(h, rec, visited_order_map, selection_sig).squeeze()",
                "self.compater_removal(h, rec, visited_order_map, selection_sig).reshape(bs, half_pos)",
            ),
        )
    # Preserve the batch dimension for single-case profiles and uneven public batches.
    for original, replacement in edits:
        if text.count(original) != 1:
            raise ValueError(f"Unexpected {method} decoder source in {source}")
        text = text.replace(original, replacement, 1)
    layers.write_text(text, encoding="utf-8")


class Timeline:
    def __init__(self, device):
        self.device = device
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        self.start = perf_counter()
        self.points = {}

    def take(self, budget, route):
        result = route.cpu().numpy()
        sync(self.device)
        self.points[budget] = dict(seconds=perf_counter() - self.start,
                                   allocated_bytes=torch.cuda.max_memory_allocated(self.device)
                                   if self.device.type == "cuda" else None,
                                   reserved_bytes=torch.cuda.max_memory_reserved(self.device)
                                   if self.device.type == "cuda" else None)
        return result


def constructors(config, upstream, checkpoint, device):
    policy = make_constructor(config, upstream).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    completed_examples = state.get("completed_examples")
    if completed_examples is None:
        completed_examples = state["history"][-1]["examples"]
    if state["config"] != config or completed_examples != config["examples"]:
        raise ValueError("Incomplete or mismatched constructor checkpoint")
    policy.load_state_dict(state["model"], strict=True)
    policy.eval()

    def decode(coords, budgets, timeline):
        encoded = policy.encode(coords)
        cost, routes, _ = rollout(policy, coords, encoded, 1, greedy=True)
        cost = cost[:, 0]
        winner = routes[:, 0]
        results = {0: timeline.take(0, winner)}
        seen = 0
        batches = torch.arange(len(coords), device=device)
        for target in budgets[1:]:
            while seen < target:
                width = min(CHUNK, target - seen)
                values, paths, _ = rollout(policy, coords, encoded, width)
                best, index = values.min(dim=1)
                winner = torch.where((best < cost)[:, None], paths[batches, index], winner)
                cost = torch.minimum(cost, best)
                seen += width
            results[target] = timeline.take(target, winner)
        return results

    return decode


def search_decoder(config, upstream, checkpoint, device, size, budgets):
    method = config["method"]
    options = ["--problem", "pdtsp", "--graph_size", str(size), "--eval_only", "--no_DDP", "--no_tb",
               "--no_progress_bar", "--no_saving", "--val_m", "1", "--T_max", str(max(budgets))]
    if device.type == "cpu":
        options += ["--no_cuda"]
    if method == "NCS":
        from ncs import import_ncs

        agent_class, get_options, _, problem_class, _ = import_ncs(upstream)
        options += ["--shared_critic", "--inference_sample_size", "128", "--inference_sample_batch", "16"]
        opts = get_options(options)
        problem = problem_class(size=size, init_val_method=opts.init_val_method, check_feasible=False)
        name = problem.name
    else:
        from n2s import closed_routes, import_n2s

        agent_class, get_options, problem_class, _ = import_n2s(upstream)
        options += ["--init_val_met", "random"]
        opts = get_options(options)
        problem = problem_class(size, opts.init_val_met)
        name = problem.NAME
    opts.device = device
    agent = agent_class(name, size, opts)
    agent.load(str(checkpoint))
    agent.eval()
    native_step = problem.step

    def decode(coords, budgets, timeline):
        goal = set(budgets)
        opts.T_max = max(goal)
        current = 0
        winner = None
        snapshots = {}

        def track(batch, state, action, previous, history, **kwargs):
            nonlocal current, winner
            if winner is None:
                winner = state.clone()
            result = native_step(batch, state, action, previous, history, **kwargs)
            new_state, _, costs, _ = result
            improvement = costs[:, 0] < previous.reshape(len(state), -1)[:, -1]
            winner = torch.where(improvement[:, None], new_state, winner)
            current += 1
            if current in goal:
                if method == "NCS":
                    visits = problem.direct_solution(winner)
                    paths = torch.cat((visits, visits[:, :1]), dim=1)
                else:
                    paths = closed_routes(winner)
                snapshots[current] = timeline.take(current, paths), paths
            return result

        problem.step = track
        try:
            if method == "NCS":
                _, _, history, _ = agent.rollout(problem, 1, {"coordinates": coords}, False)
            else:
                _, _, history, _ = agent.rollout(problem, 1, {"coordinates": coords}, do_sample=True)
        finally:
            problem.step = native_step
        if snapshots.keys() != goal or current != max(goal):
            raise ValueError("Native search did not complete the requested budgets")
        for budget, (_, paths) in snapshots.items():
            official = route_lengths(coords, paths[:, None])[:, 0].cpu().numpy()
            expected = history[:, budget].cpu().numpy()
            np.testing.assert_allclose(official, expected, rtol=4e-6, atol=2e-7)
        return {budget: paths for budget, (paths, _) in snapshots.items()}

    return decode


def data_batches(coordinates, public, width):
    sizes = defaultdict(list)
    for index, instance in coordinates.items():
        sizes[len(instance)].append(index)
    for size, indices in sorted(sizes.items()):
        for start in range(0, len(indices), width):
            selected = indices[start:start + width]
            original = [coordinates[index] for index in selected]
            normalized = np.stack([isotropic_normalize(case) for case in original]) if public else np.stack(original)
            yield selected, original, normalized, size - 1


def verify_budgets(original, results, budgets):
    previous = None
    previous_route = None
    for budget in budgets:
        routes = results[budget]
        lengths = np.asarray([valid_length(xy, route) for xy, route in zip(original, routes, strict=True)])
        rounding = np.zeros(len(lengths), dtype=bool) if previous is None else lengths > previous
        if np.any(rounding):
            if np.any(lengths[rounding] - previous[rounding] > 3e-6 * previous[rounding]):
                raise ValueError("The incumbent became longer at a larger budget")
            routes[rounding] = previous_route[rounding]
            lengths[rounding] = previous[rounding]
        previous = lengths
        previous_route = routes
        yield budget, lengths, routes, rounding


@torch.inference_mode()
def evaluate(args, device):
    completion = json.loads((args.run / "done.json").read_text("utf-8"))
    config = completion["config"]
    if config["method"] != args.method or config["smoke"] != args.smoke or config["initialization"] != "random":
        raise ValueError("Incompatible model lineage")
    checkpoint = args.run / completion["checkpoint"]
    if digest(checkpoint) != completion["sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    cases, manifest = load_test(args.data, args.group, args.start, args.stop)
    public = args.group in PUBLIC
    profile = args.mode == "profile"
    constructor = args.method in CONSTRUCTORS
    ablation = config["variant"] != "full" or config["seed"] != 17
    if args.budgets is not None:
        budgets = tuple(args.budgets)
    elif constructor:
        budgets = (0,) if ablation else CONSTRUCTOR_BUDGETS
    else:
        budgets = SEARCH_BUDGETS
    if tuple(sorted(set(budgets))) != budgets or (constructor and budgets[0] != 0) or (not constructor and 0 in budgets):
        raise ValueError("Invalid inference budget order")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    decoded = constructors(config, args.upstream, checkpoint, device) if constructor else None
    base_info = hardware(device)
    temporary = args.output.with_suffix(".pending")
    warmed = set()
    decoders = {}
    with gzip.GzipFile(temporary, "wb", compresslevel=4, mtime=0) as output:
        for width in ((1, BATCH) if profile else (BATCH,)):
            for ids, originals, inputs, size in data_batches(cases, public, width):
                if decoded is None and size not in decoders:
                    decoders[size] = search_decoder(config, args.upstream, checkpoint, device, size, budgets)
                decode = decoded if decoded is not None else decoders[size]
                warmup_key = size, len(ids)
                if profile and warmup_key not in warmed:
                    for _ in range(WARMUPS):
                        timing = Timeline(device)
                        decode(torch.from_numpy(inputs).to(device), budgets, timing)
                    warmed.add(warmup_key)
                seed = EVALUATION_SEED + ids[0]
                torch.manual_seed(seed)
                random.seed(seed)
                np.random.seed(seed)
                timeline = Timeline(device)
                results = decode(torch.from_numpy(inputs).to(device), budgets, timeline)
                for budget, lengths, routes, rounding in verify_budgets(originals, results, budgets):
                    for offset, index in enumerate(ids):
                        info = dict(group=args.group, case_id=f"{args.group}-{index:05d}",
                                    instance_sha256=instance_hash(originals[offset]), method=args.method,
                                    variant=config["variant"], seed=config["seed"], training_group=config["group"],
                                    customers=size, budget=budget, length=float(lengths[offset]),
                                    canonical_route=routes[offset].tolist(), fp32_incumbent_tie=bool(rounding[offset]),
                                    batch_first=ids[0], batch_size=len(ids), batch_limit=width, chunk=CHUNK if constructor else None,
                                    decode_seed=seed, warmups=WARMUPS if profile else 0,
                                    checkpoint_sha256=completion["sha256"], hardware=base_info, **timeline.points[budget])
                        if public:
                            info["source_id"] = manifest["cases"][index]["source_id"]
                        output.write((json.dumps(info, allow_nan=False, separators=(",", ":")) + "\n").encode())
    temporary.replace(args.output)
    print(f"Verified {args.method} {args.group} {args.start}:{args.stop} {budgets}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("evaluate", "profile"))
    parser.add_argument("group")
    parser.add_argument("method", choices=(*CONSTRUCTORS, "NCS", "N2S"))
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--native-device-path", action="store_true")
    parser.add_argument("--budgets", nargs="+", type=int)
    args = parser.parse_args()
    if args.native_device_path and (args.method in CONSTRUCTORS or args.device != "cuda" or args.mode != "evaluate"):
        parser.error("--native-device-path applies to CUDA native-search route evaluation")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    if args.method in CONSTRUCTORS:
        evaluate(args, device)
    else:
        with TemporaryDirectory(prefix=f"pdtsp-{args.method.lower()}-") as scratch:
            upstream = Path(scratch)
            prepare_search_source(args.upstream, upstream, args.method, args.native_device_path)
            args.upstream = upstream
            evaluate(args, device)


if __name__ == "__main__":
    main()
