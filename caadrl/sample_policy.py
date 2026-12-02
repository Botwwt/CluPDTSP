"""Sample the successor policy and tune sampling on independent PDP20 cases."""

from argparse import ArgumentParser
from hashlib import file_digest
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .construction import route_lengths
from .fit_pdp20 import PooledValue, draw, eligibility
from .instances import generate, instance_hash, synthetic_set
from .successor_value import RequestStates, distmat, read_model


BUDGETS = (0, 1280, 12800)
SEARCH = ("NCS", "N2S")
CONSTRUCTION = ("Heter", "POMO")
TUNING_SEED = 484394119


@torch.inference_mode()
def unique_draw(actor, model, xy, budget, rng, tau, prior):
    """Reuse exactly the neural score of each encountered prefix state."""

    nodes = xy.shape[1]
    pairs = (nodes - 1) // 2
    num_codes = 3**pairs
    if num_codes * nodes**2 * len(xy) > 2**63 - 1:
        raise ValueError("Use explicit rollout states for this problem size")
    d = distmat(xy)
    encoded = actor.encode_nodes(xy)
    prepared = model.prepare(encoded[0], d, pairs)
    cache = actor.encode(xy, encoded_nodes=encoded) if prior else None
    steps = 3 ** torch.arange(pairs, device=xy.device)
    delta = torch.cat((steps[:1] * 0, steps, steps))
    lanes = torch.arange(len(xy), device=xy.device)
    first = last = torch.zeros((len(xy), budget + 1), dtype=torch.long, device=xy.device)
    state = torch.zeros_like(last)
    path = [last]
    multiplier = nodes if prior else 1
    pitch = num_codes * nodes * multiplier
    for depth in range(nodes - 1):
        local = state * nodes * multiplier + last * multiplier + (first if prior else 0)
        key = lanes[:, None] * pitch + local
        unique, back = torch.unique(key, sorted=True, return_inverse=True)
        site = unique // pitch
        sizes = torch.bincount(site, minlength=len(xy))
        position = torch.arange(unique.numel(), device=xy.device) - (sizes.cumsum(0) - sizes)[site]
        layout = torch.zeros((len(xy), int(sizes.max().item())), device=xy.device, dtype=torch.long)
        layout[site, position] = unique % pitch
        endpoint = layout // multiplier % nodes
        status = layout[..., None] // (nodes * multiplier) // steps % 3
        legal = eligibility(status)
        cost = d[lanes[:, None], endpoint] + model(prepared, status)
        score = -cost / tau
        if prior:
            p = actor.probabilities(cache, layout % nodes, endpoint, ~legal)
            score += prior * p.clamp_min(1e-12).log()
        score.masked_fill_(~legal, -torch.inf)
        original = score[site, position][back]
        noise = (
            -torch.rand(original.shape, device=xy.device, generator=rng)
            .clamp_min_(1e-12)
            .log()
            .neg()
            .log()
        )
        nxt = (original + noise).argmax(-1)
        nxt[:, 0] = original[:, 0].argmax(-1)
        state = state + delta[nxt]
        first = nxt if depth == 0 else first
        last = nxt
        path.append(last)
    assert (state == num_codes - 1).all()
    path.append(torch.zeros_like(last))
    return torch.stack(path, -1)


def paths_length(xy, routes):
    size = xy.shape[1] - 1
    pairs = size // 2
    assert np.all(routes[..., 0] == 0) and np.all(routes[..., -1] == 0)
    assert np.all(np.sort(routes[..., :-1], axis=-1) == np.arange(size + 1))
    idx = np.argsort(routes[..., :-1], axis=-1)
    assert np.all(idx[..., 1 : pairs + 1] < idx[..., pairs + 1 :])
    points = xy.astype(np.float64)[np.arange(len(xy))[:, None, None], routes]
    length = np.linalg.norm(np.diff(points, axis=-2), axis=-1).sum(-1)
    assert (np.diff(length, axis=1) <= 1e-8).all()
    return length


@torch.inference_mode()
def evaluate(actor, model, xy, budgets, tau, prior, seed, batch_size):
    dev = torch.device("cuda")
    pts = torch.as_tensor(xy, device=dev)
    rng = torch.Generator(device=dev).manual_seed(seed)
    records = []
    timings = []
    for _ in range(2):
        warm = unique_draw(actor, model, pts[:batch_size], budgets[-1], rng, tau, prior)
    del warm
    rng.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    for group in pts.split(batch_size):
        torch.cuda.synchronize()
        start = perf_counter()
        routes = unique_draw(actor, model, group, budgets[-1], rng, tau, prior)
        lengths = route_lengths(group, routes)
        selection = torch.stack([lengths[:, : b + 1].argmin(-1) for b in budgets], -1)
        selected = routes[torch.arange(len(group), device=dev)[:, None], selection].cpu().numpy()
        records.append(selected)
        timings.append(perf_counter() - start)
    memory = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    paths = np.concatenate(records)
    lengths = paths_length(xy, paths)
    return (
        paths,
        lengths,
        dict(
            batch=batch_size,
            total_seconds=sum(timings),
            median_batch_seconds=float(np.median(timings)),
            peak_allocated_bytes=memory,
            peak_reserved_bytes=reserved,
        ),
    )


def archived_scores(path, g, xy):
    answer = {}
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["group"] != g:
                continue
            index = int(row["case_id"].rsplit("-", 1)[-1])
            if index < len(xy):
                assert index not in answer and row["instance_sha256"] == instance_hash(xy[index])
                answer[index] = row["lengths"]
    assert sorted(answer) == list(range(len(xy)))
    return {
        key: float(np.mean([answer[i][key] for i in range(len(xy))]))
        for key in sorted(answer[0])
        if not key.startswith("CAADRL/")
    }


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    gpu = torch.device("cuda")
    actor, cfg, parent = read_model(args.checkpoint, gpu)
    weights = torch.load(args.weights, map_location=gpu, weights_only=True)
    assert parent == weights["metadata"]["parent"]
    model = PooledValue(cfg["width"]).to(gpu).eval()
    model.load_state_dict(weights["successor"])
    distribution = cfg["distribution"]
    size = cfg["size"]
    args.output.mkdir(parents=True, exist_ok=False)
    seed = [TUNING_SEED, size, int(distribution == "uniform")]
    check = generate(np.random.default_rng(seed), 12, size, distribution)
    sample = torch.as_tensor(check, device=gpu)
    generator = torch.Generator(device=gpu)
    a = draw(actor, model, sample, 128, generator.manual_seed(43022), 0.04, 0.10)
    b = unique_draw(actor, model, sample, 128, generator.manual_seed(43022), 0.04, 0.10)
    assert torch.equal(a, b), "Score reuse changed a seeded FP32 rollout"
    torch.set_float32_matmul_precision("high")
    if args.setting is None:
        xy = generate(np.random.default_rng(seed), args.cases, size, distribution)
        state = RequestStates(size // 2, gpu)
        exact = torch.cat(
            [
                state.exact(distmat(torch.as_tensor(z, device=gpu, dtype=torch.double)))[
                    :, 0, 0
                ].cpu()
                for z in np.array_split(xy, max(1, len(xy) // 8))
            ]
        ).numpy()
        alternatives = [
            (0.023, 0),
            (0.032, 0),
            (0.044, 0),
            (0.058, 0),
            (0.035, 0.10),
            (0.051, 0.10),
        ]
        if args.temperatures:
            alternatives = [(tau, 0.0) for tau in args.temperatures]
        outcomes = []
        for tau, prior in alternatives:
            paths, length, resources = evaluate(
                actor,
                model,
                xy,
                (0, min(1280, max(1, args.samples // 10)), args.samples),
                tau,
                prior,
                958024,
                args.batch,
            )
            assert (length >= exact[:, None] - 1e-8).all()
            row = dict(
                temperature=tau,
                prior=prior,
                means=length.mean(0).tolist(),
                gap_to_exact=(100 * (length.mean(0) / exact.mean() - 1)).tolist(),
                resources=resources,
            )
            outcomes.append(row)
            print(distribution, size, json.dumps(row), flush=True)
        best = min(outcomes, key=lambda r: r["means"][-1])
        report = dict(
            group=f"{distribution}-{size:03d}",
            weights=digest(args.weights),
            seed=seed,
            cases=len(xy),
            budgets=[0, min(1280, max(1, args.samples // 10)), args.samples],
            outcomes=outcomes,
            selected=best,
        )
    else:
        chosen = json.loads(args.setting.read_bytes())
        assert chosen["weights"] == digest(args.weights)
        assert chosen["group"] == f"{distribution}-{size:03d}"
        assert args.references is not None and args.cases == 10000
        assert chosen["budgets"][-1] == BUDGETS[-1]
        choice = chosen["selected"]
        tau, prior = choice["temperature"], choice["prior"]
        xy = synthetic_set(distribution, size)
        paths, length, resources = evaluate(
            actor, model, xy, BUDGETS, tau, prior, 516081, args.batch
        )
        ref = archived_scores(args.references, chosen["group"], xy)
        constructive = {b: [ref[f"{m}/{b}"] for m in CONSTRUCTION] for b in BUDGETS}
        highest = constructive[12800] + [ref[f"{m}/3000"] for m in SEARCH]
        profiles = {}
        for batch in (1, args.batch):
            for budget in BUDGETS:
                torch.cuda.empty_cache()
                _, _, one = evaluate(
                    actor, model, xy[: args.profile_cases], (budget,), tau, prior, 516081, batch
                )
                profiles[f"{batch}/{budget}"] = one
        with gzip.GzipFile(args.output / "routes.jsonl.gz", "wb", mtime=0) as out:
            for i, (row, values) in enumerate(zip(paths, length, strict=True)):
                common = dict(
                    case_id=f"{chosen['group']}-{i:05d}", instance_sha256=instance_hash(xy[i])
                )
                for budget, route, cost in zip(BUDGETS, row, values, strict=True):
                    item = dict(common, budget=budget, length=float(cost), route=route.tolist())
                    out.write((json.dumps(item, separators=(",", ":")) + "\n").encode("utf-8"))
        means = length.mean(0)
        report = dict(
            group=chosen["group"],
            cases=len(xy),
            budgets=BUDGETS,
            means=means.tolist(),
            greedy_rank=1 + sum(ref[f"{m}/0"] < float(means[0]) - 1e-8 for m in CONSTRUCTION),
            sample_rank=1 + sum(v < float(means[-1]) - 1e-8 for v in highest),
            constructive_ranks=[
                1 + sum(v < float(mu) - 1e-8 for v in constructive[b])
                for b, mu in zip(BUDGETS, means, strict=True)
            ],
            archived_baselines=ref,
            settings=choice,
            weights=digest(args.weights),
            parent=parent,
            resources=resources,
            profiles=profiles,
            profile_cases=args.profile_cases,
            hardware=torch.cuda.get_device_name(),
            arithmetic="FP32 with high matmul precision",
        )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("checkpoint", "weights", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--cases", type=int, default=256)
    p.add_argument("--samples", type=int, default=1280)
    p.add_argument("--profile-cases", type=int, default=64)
    p.add_argument("--temperatures", type=float, nargs="+")
    p.add_argument("--setting", type=Path)
    p.add_argument("--references", type=Path)
    main(p.parse_args())
