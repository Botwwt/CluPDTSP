"""Generate and score tours from the revised CAADRL checkpoint."""

from argparse import ArgumentParser, ArgumentTypeError
from functools import partial
import json
from pathlib import Path

from .evaluate_unified import BUDGETS, DIST, SIZES, TRANSFER, universal_draw
from .fit_factored import rollout
from .fit_unified import load_unified, sha
from .instances import instance_hash, synthetic_set, valid_length


def positive_integer(value):
    result = int(value)
    if result < 1:
        raise ArgumentTypeError("expected a positive integer")
    return result


def sampling_decoder(customers, weight_dir, policy, device, parent_hash):
    threshold = policy["role_threshold"]
    if customers != 80:
        from .conditional_sampler import role_draw

        return partial(role_draw, threshold=threshold)

    import torch

    from .edge_support import EdgeSupport
    from .extended_role_sampler import role_draw

    readout_path = weight_dir / "edge-support.pt"
    if sha(readout_path) != policy["weights_sha256"]["edge-support.pt"]:
        raise ValueError("Role readout checksum does not match weights/policy.json")
    checkpoint = torch.load(readout_path, map_location=device, weights_only=True)
    if checkpoint["parent"] != parent_hash:
        raise ValueError("Role readout was fitted to a different model checkpoint")
    edge = EdgeSupport(checkpoint["width"]).to(device).eval()
    edge.load_state_dict(checkpoint["model"])
    return partial(role_draw, threshold=threshold, edge_head=edge)


def evaluate(args):
    import numpy as np
    import torch

    distribution, size = args.group.split("-")
    customers = int(size)
    count_limit = 256 if customers in TRANSFER else 10_000
    if args.cases > count_limit:
        raise ValueError(f"{args.group} supports at most {count_limit} evaluated cases")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation")
    if args.sample and args.device != "cuda":
        raise ValueError("Role-conditioned sampling requires --device cuda and Triton")

    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    checkpoint = args.weights / "unified.pt"
    policy = json.loads((args.weights / "policy.json").read_text(encoding="utf-8"))
    checkpoint_hash = sha(checkpoint)
    if checkpoint_hash != policy["weights_sha256"]["unified.pt"]:
        raise ValueError("Checkpoint checksum does not match weights/policy.json")
    actor, head, _ = load_unified(checkpoint, device)
    settings = dict(policy["selected"])
    temperature = settings.pop("temperature")
    greedy = partial(universal_draw, **settings)
    draw = greedy
    budgets = BUDGETS[:1]
    if args.sample:
        decoder = sampling_decoder(customers, args.weights, policy, device, checkpoint_hash)
        sampled = partial(universal_draw, decoder=decoder, **settings)
        budgets = BUDGETS

        def draw(actor, head, xy, samples, generator, temperature):
            incumbent = greedy(actor, head, xy, 0, generator, temperature)
            candidates = sampled(actor, head, xy, samples, generator, temperature)
            candidates[:, :1] = incumbent
            return candidates

    points = synthetic_set(distribution, customers, args.cases)
    routes, _, resources = rollout(
        actor,
        head,
        points,
        budgets,
        temperature,
        args.batch,
        policy["evaluation_seed"],
        draw_routes=draw,
    )
    lengths = np.asarray(
        [
            [valid_length(coords, route) for route in selected]
            for coords, selected in zip(points, routes, strict=True)
        ]
    )
    if (np.diff(lengths, axis=1) > 1e-6).any():
        raise RuntimeError("The nested sample pool returned a longer tour at a larger budget")

    report = {
        "group": args.group,
        "cases": len(points),
        "device": str(device),
        "checkpoint_sha256": checkpoint_hash,
        "budgets": list(budgets),
        "mean_lengths": lengths.mean(axis=0).tolist(),
        "resources": resources,
    }
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            for i, (coords, choices, costs) in enumerate(zip(points, routes, lengths, strict=True)):
                stamp = instance_hash(coords)
                for budget, route, length in zip(budgets, choices, costs, strict=True):
                    record = {
                        "case_id": f"{args.group}-{i:05d}",
                        "instance_sha256": stamp,
                        "budget": budget,
                        "route": route.tolist(),
                        "length": float(length),
                    }
                    file.write(json.dumps(record, separators=(",", ":")) + "\n")
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group",
        default="clustered-010",
        choices=[f"{dist}-{size:03d}" for dist in DIST for size in SIZES + TRANSFER],
    )
    parser.add_argument("--cases", type=positive_integer, default=8)
    parser.add_argument("--batch", type=positive_integer, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="also evaluate the 1,280- and 12,800-sample budgets from one pool",
    )
    parser.add_argument(
        "--weights", type=Path, default=Path(__file__).resolve().parents[1] / "weights"
    )
    parser.add_argument("--output", type=Path, help="write per-instance routes to a new JSONL file")
    args = parser.parse_args()
    try:
        report = evaluate(args)
    except (FileNotFoundError, FileExistsError, ValueError, ModuleNotFoundError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
