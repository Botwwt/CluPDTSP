"""Train, evaluate and profile the CAADRL, Heter-AM and POMO policies."""

import argparse
from copy import deepcopy
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from scipy.stats import ttest_rel
import torch

from baselines import HeterAM, PomoPDP, UPSTREAM
from construction import CAADRL, VARIANTS, decode_budgets, rollout
from instances import (DISTRIBUTIONS, generate, instance_hash, isotropic_normalize,
                       lilim_cases, synthetic_set, valid_length)


METHODS = ("CAADRL", "Heter", "POMO")
DECODE_SEED = 141733


def make_policy(config, upstream):
    common = dict(width=config["width"], layers=config["layers"], heads=config["heads"])
    if config["method"] == "CAADRL":
        return CAADRL(config["variant"], **common)
    if config["method"] == "Heter":
        return HeterAM(upstream, **common)
    return PomoPDP(upstream, **common)


def hardware(device):
    gpu = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    return {
        "platform": platform.platform(), "torch": str(torch.__version__),
        "numpy": np.__version__, "cuda": torch.version.cuda,
        "device": gpu.name if gpu else "CPU",
        "device_memory_bytes": gpu.total_memory if gpu else None,
        "driver": os.environ.get("PDTSP_PROFILE_DRIVER"),
        "cpu_threads": torch.get_num_threads(), "hostname": platform.node(),
    }


def _torch_save_atomic(payload, path):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.inference_mode()
def greedy_lengths(policy, instances, batch_size, device):
    training = policy.training
    policy.eval()
    lengths = []
    for batch in np.array_split(instances, np.arange(batch_size, len(instances), batch_size)):
        coords = torch.from_numpy(batch).to(device)
        decoded = decode_budgets(policy, coords, (0,), 1)
        lengths.extend(decoded[0][0].cpu().tolist())
    policy.train(training)
    return np.asarray(lengths)


def train(args, device):
    layers = args.layers if args.layers is not None else (3 if args.method == "Heter" else 6)
    config = {key: getattr(args, key) for key in
              ("method", "variant", "distribution", "size", "seed", "epochs", "batch_size",
               "microbatch", "width", "heads", "validation_count", "validation_interval")}
    config["layers"] = layers
    config["upstream_commit"] = (UPSTREAM["Heter-AM"][1] if args.method == "Heter"
                                 else UPSTREAM["POMO"][1] if args.method == "POMO" else None)
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not args.resume:
        raise FileExistsError(f"Checkpoint already exists: {out}")
    torch.manual_seed(args.seed)
    policy = make_policy(config, args.upstream).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
    baseline = deepcopy(policy).eval() if args.method == "Heter" else None
    history = []
    if args.resume:
        saved = torch.load(out, map_location=device, weights_only=True)
        if saved["config"] != config:
            raise ValueError("Resume must use the original training configuration")
        policy.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if baseline is not None:
            baseline.load_state_dict(saved["baseline"])
        history = saved["history"]
    validation = synthetic_set(args.distribution, args.size, args.validation_count, "validation")
    frozen_validation = (greedy_lengths(baseline, validation, args.microbatch, device)
                         if baseline is not None else None)

    for epoch in range(len(history) + 1, args.epochs + 1):
        torch.manual_seed(args.seed * 100_003 + epoch)
        rng = np.random.default_rng([args.seed, args.size, epoch])
        batch = generate(rng, args.batch_size, args.size, args.distribution)
        optimizer.zero_grad(set_to_none=True)
        epoch_length = 0.0
        for cpu_batch in np.array_split(batch, np.arange(args.microbatch, len(batch), args.microbatch)):
            coords = torch.from_numpy(cpu_batch).to(device)
            cache = policy.encode(coords)
            forced = None
            if args.method != "Heter" and args.variant != "single-rollout":
                forced = torch.arange(1, args.size // 2 + 1, device=device)
            count = 1 if forced is None else len(forced)
            costs, _, ll = rollout(policy, coords, cache, count, forced_starts=forced,
                                   track_log_likelihood=True)
            if forced is not None:
                reference = costs.mean(dim=1, keepdim=True)
            else:
                with torch.no_grad():
                    scorer = baseline if baseline is not None else policy
                    reference = rollout(scorer, coords, scorer.encode(coords), 1, greedy=True)[0]
            fraction = len(cpu_batch) / len(batch)
            (((costs - reference).detach() * ll).mean() * fraction).backward()
            epoch_length += float(costs.detach().mean()) * fraction
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        point = {"epoch": epoch, "mean_training_length": epoch_length}
        validate = (epoch == 1 or epoch % args.validation_interval == 0 or epoch == args.epochs)
        if validate:
            observed = greedy_lengths(policy, validation, args.microbatch, device)
            point["mean_validation_length"] = float(observed.mean())
            if baseline is not None:
                improvement = observed - frozen_validation
                if (improvement.mean() < 0 and
                        ttest_rel(observed, frozen_validation, alternative="less").pvalue < 0.05):
                    baseline.load_state_dict(policy.state_dict())
                    frozen_validation = observed
                    point["updated_rollout_baseline"] = True
        history.append(point)
        if validate:
            payload = dict(config=config, model=policy.state_dict(), optimizer=optimizer.state_dict(),
                           baseline=None if baseline is None else baseline.state_dict(),
                           history=history, hardware=hardware(device))
            _torch_save_atomic(payload, out)
            print(json.dumps(point), flush=True)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_with_resources(trainer, args, device, directory):
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    trainer(args, device)
    sync(device)
    elapsed = perf_counter() - start
    allocated = reserved = None
    if device.type == "cuda":
        allocated = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
    array = os.environ.get("SLURM_ARRAY_JOB_ID")
    index = os.environ.get("SLURM_ARRAY_TASK_ID")
    job = f"{array}_{index}" if array and index else os.environ.get("SLURM_JOB_ID", "local")
    if job != "local" and not all(part.isdecimal() for part in job.split("_")):
        raise ValueError(f"Unexpected Slurm training allocation: {job}")
    record = dict(job=job, wall_seconds=elapsed, peak_allocated_bytes=allocated,
                  peak_reserved_bytes=reserved, device=hardware(device)["device"])
    destination = directory / f"training-resources-{job}.json"
    partial = destination.with_suffix(".json.partial")
    partial.write_text(json.dumps(record, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(partial, destination)
    print(f"Training phase resources: {destination}", flush=True)


def time_decode(decoder, batch, device):
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    results = decoder(torch.from_numpy(batch).to(device))
    outputs = {budget: (cost.cpu().numpy(), route.cpu().numpy())
               for budget, (cost, route) in results.items()}
    sync(device)
    seconds = perf_counter() - start
    peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    reserved_bytes = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
    return outputs, seconds, peak_bytes, reserved_bytes


def evaluation_data(args):
    if args.lilim_archive is not None:
        group = f"lilim-{args.lilim_group}"
        cases = lilim_cases(args.lilim_archive, group)
        # Batch only equal-size instances. Record IDs before any padding.
        for size in sorted({len(case.xy) for case in cases}):
            same_size = [case for case in cases if len(case.xy) == size]
            for start in range(0, len(same_size), args.batch_size):
                batch = same_size[start:start + args.batch_size]
                yield group, [case.case_id for case in batch], [case.xy for case in batch], np.stack(
                    [isotropic_normalize(case.xy) for case in batch])
    else:
        group = f"{args.distribution}-{args.size:03d}"
        source = synthetic_set(args.distribution, args.size, args.count)
        for start in range(0, len(source), args.batch_size):
            batch = source[start:start + args.batch_size]
            yield group, [f"{group}-{i:05d}" for i in range(start, start + len(batch))], batch, batch


@torch.inference_mode()
def run_evaluation(args, device, config, decoder, checkpoint_sha, *, batches=None, batch_offset=0):
    batches = list(evaluation_data(args) if batches is None else batches)
    torch.manual_seed(DECODE_SEED)
    for i in range(args.warmup_batches):
        time_decode(decoder, batches[i % len(batches)][3], device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".partial")
    if args.out.exists():
        raise FileExistsError(f"Results already exist: {args.out}")
    info = hardware(device)
    with temporary.open("x", encoding="utf-8") as output:
        for batch_index, (group, ids, originals, inputs) in enumerate(batches, start=batch_offset):
            torch.manual_seed(DECODE_SEED + batch_index)
            decoded, elapsed, peak, reserved = time_decode(decoder, inputs, device)
            for budget, (costs, routes) in decoded.items():
                for i, (case_id, xy, cost, route) in enumerate(zip(ids, originals, costs, routes)):
                    length = valid_length(xy, route)
                    normalized_length = valid_length(inputs[i], route)
                    if not np.isclose(normalized_length, cost, rtol=2e-6, atol=1e-7):
                        raise ValueError(f"Scoring mismatch for {case_id}: {normalized_length} vs {cost}")
                    record = dict(case_id=case_id, group=group, instance_sha256=instance_hash(xy),
                                  customers=len(xy) - 1, method=config["method"], seed=config["seed"],
                                  variant=config["variant"], training_size=config["size"],
                                  training_distribution=config["distribution"], budget=budget,
                                  length=length, canonical_route=route.tolist(), batch_index=batch_index,
                                  batch_size=len(ids), time_seconds=elapsed, peak_gpu_bytes=peak,
                                  peak_gpu_reserved_bytes=reserved,
                                  decode_seed=DECODE_SEED + batch_index, sample_chunk=args.sample_chunk,
                                  requested_budgets=args.budgets, checkpoint_sha256=checkpoint_sha,
                                  warmup_batches=args.warmup_batches, hardware=info)
                    output.write(json.dumps(record, allow_nan=False) + "\n")
            output.flush()
    os.replace(temporary, args.out)
    print(f"Validated {sum(len(ids) for _, ids, _, _ in batches)} cases: {args.out}", flush=True)


def eval_policy(args, device):
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    if len(saved["history"]) != config["epochs"]:
        raise ValueError("Evaluation requires a completed training checkpoint")
    policy = make_policy(config, args.upstream).to(device)
    policy.load_state_dict(saved["model"])
    policy.eval()
    with args.checkpoint.open("rb") as file:
        checksum = file_digest(file, "sha256").hexdigest()

    def decoder(coords):
        results = decode_budgets(policy, coords, args.budgets, args.sample_chunk)
        return {budget: results[budget] for budget in args.budgets}

    run_evaluation(args, device, config, decoder, checksum)


def dataset_arguments(parser):
    parser.add_argument("--distribution", choices=DISTRIBUTIONS, default="clustered")
    parser.add_argument("--size", type=int, default=80, help="number of customer nodes")


def evaluation_arguments(parser):
    dataset_arguments(parser)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--count", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sample-chunk", type=int, default=128)
    parser.add_argument("--warmup-batches", type=int, default=3)
    parser.add_argument("--budgets", type=int, nargs="+", default=[0, 1280, 12800])
    parser.add_argument("--lilim-archive", type=Path)
    parser.add_argument("--lilim-group", choices=("100", "200"))
    parser.add_argument("--out", type=Path, required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--upstream", type=Path, default=Path("upstream"))
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    dataset_arguments(training)
    training.add_argument("--method", choices=METHODS, default="CAADRL")
    training.add_argument("--variant", choices=VARIANTS, default="full")
    training.add_argument("--seed", type=int, required=True)
    training.add_argument("--epochs", type=int, default=800)
    training.add_argument("--batch-size", type=int, default=512)
    training.add_argument("--microbatch", type=int, default=16)
    training.add_argument("--width", type=int, default=128)
    training.add_argument("--layers", type=int)
    training.add_argument("--heads", type=int, default=8)
    training.add_argument("--validation-count", type=int, default=128)
    training.add_argument("--validation-interval", type=int, default=20)
    training.add_argument("--resume", action="store_true")
    training.add_argument("--out", required=True, type=Path)
    evaluation_arguments(sub.add_parser("evaluate"))
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1 or args.size < 2 or args.size % 2:
        parser.error("Use positive batch size and threads and an even customer count")
    if args.command == "train":
        if (args.epochs < 1 or args.microbatch < 1 or args.validation_interval < 1
                or args.seed < 0 or args.width < 1 or args.heads < 1 or args.width % args.heads
                or (args.layers is not None and args.layers < 1)):
            parser.error("Invalid training configuration")
        if args.method != "CAADRL" and args.variant != "full":
            parser.error("Architectural variants apply only to CAADRL")
    else:
        if min(args.budgets) < 0 or args.sample_chunk < 1 or args.warmup_batches < 0:
            parser.error("Invalid evaluation budgets")
        if (args.lilim_archive is None) != (args.lilim_group is None):
            parser.error("Supply both --lilim-archive and --lilim-group")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.command == "train":
        train_with_resources(train, args, device, args.out.parent)
    else:
        eval_policy(args, device)


if __name__ == "__main__":
    main()
