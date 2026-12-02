"""Select one sampling policy and apply it to all unified PDP test groups."""

from argparse import ArgumentParser
from functools import partial
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from .fit_factored import rollout
from .fit_pair_gap import draw
from .fit_unified import load_unified, sha
from .instances import generate, instance_hash, isotropic_normalize, synthetic_set, valid_length


BUDGETS = (0, 1280, 12800)
SIZES = (10, 20, 40, 80)
TRANSFER = (100, 200, 300, 500)
DIST = ("clustered", "uniform")
CALIBRATION_SEED = 847922135
CHOICES = (
    (0.00402, 0.65, 0.45, "constant"),
    (0.00402, 0.65, 0.45, "mixture"),
    (0.0065, 0.65, 0.45, "mixture"),
    (0.0030, 0.80, 0.40, "mixture"),
    (0.0040, 0.75, 0.60, "mixture"),
    (0.0050, 0.60, 0.25, "mixture"),
)


@torch.inference_mode()
def universal_draw(
    actor,
    model,
    xy,
    samples,
    random,
    temperature,
    *,
    priority_temperature,
    learned_scale,
    schedule,
    decoder=None,
):
    if samples and schedule == "mixture":
        lane = torch.arange(samples + 1, device=xy.device)
        # Lane zero retains the Greedy route. The same mixture recurs across all sampled lanes.
        k = (lane - 1).remainder(4)
        gap_scale = xy.new_tensor([0.60, 0.85, 1.15, 1.65])[k][None, :, None]
        order_scale = xy.new_tensor([0.72, 0.9, 1.15, 1.45])[k][None, :, None]
        temperature = temperature * gap_scale
        priority_temperature = priority_temperature * order_scale
    decode = draw if decoder is None else decoder
    return decode(
        actor,
        model,
        xy,
        samples,
        random,
        temperature,
        priority_temperature=priority_temperature,
        learned_scale=learned_scale,
    )


def predict(actor, model, xy, budgets, choice, batch, seed, *, score_coords=None):
    policy = partial(
        universal_draw,
        priority_temperature=choice["priority_temperature"],
        learned_scale=choice["learned_scale"],
        schedule=choice["schedule"],
    )
    return rollout(
        actor,
        model,
        xy,
        budgets,
        choice["temperature"],
        batch,
        seed,
        draw_routes=policy,
        score_coords=score_coords,
    )


def calibration(actor, model, metadata, args):
    cases = {}
    teachers = {}
    for label in metadata["labels"]:
        group = label["group"]
        d, n = group.split("-")
        size = int(n)
        xy = generate(
            np.random.default_rng([CALIBRATION_SEED, size, DIST.index(d)]), args.cases, size, d
        )
        hashes = set(map(instance_hash, xy))
        for split in ("validation", "test"):
            assert hashes.isdisjoint(map(instance_hash, synthetic_set(d, size, split=split)))
        path = args.data / label["name"]
        assert sha(path) == label["sha256"]
        assert hashes.isdisjoint(map(instance_hash, np.load(path)["coords"]))
        cases[group] = xy
        teachers[group] = label["teacher_mean"]
    sweep = []
    pick_budget = (0, min(1280, max(1, args.samples // 10)), args.samples)
    for tau, t_order, a, schedule in CHOICES:
        choice = dict(
            temperature=tau, priority_temperature=t_order, learned_scale=a, schedule=schedule
        )
        results = {}
        for group, xy in cases.items():
            _, cost, resource = predict(actor, model, xy, pick_budget, choice, args.batch, 408701)
            results[group] = dict(means=cost.mean(0).tolist(), resources=resource)
        score = float(np.mean([r["means"][-1] / teachers[g] for g, r in results.items()]))
        row = dict(choice, selection_score=score, groups=results)
        sweep.append(row)
        print(
            "calibration",
            json.dumps(
                dict(
                    choice,
                    selection_score=score,
                    upper_lengths={g: r["means"][-1] for g, r in results.items()},
                )
            ),
            flush=True,
        )
    preferred = min(sweep, key=lambda row: row["selection_score"])
    choice = {
        key: preferred[key]
        for key in ("temperature", "priority_temperature", "learned_scale", "schedule")
    }
    return dict(
        seed=CALIBRATION_SEED,
        cases_per_group=args.cases,
        budgets=pick_budget,
        selected=choice,
        outcomes=sweep,
        objective="macro mean of S-max length divided by corresponding training teacher mean",
    )


def write_routes(file, ids, xy, route, cost, group):
    with gzip.GzipFile(file, "wb", mtime=0) as stream:
        for case, p, selected, lengths in zip(ids, xy, route, cost, strict=True):
            stamp = instance_hash(p)
            for b, seq, total in zip(BUDGETS, selected, lengths, strict=True):
                row = dict(
                    group=group,
                    case_id=case,
                    instance_sha256=stamp,
                    budget=b,
                    route=seq.tolist(),
                    length=float(total),
                )
                stream.write((json.dumps(row, separators=(",", ":")) + "\n").encode())


def public_inputs(path, group):
    found = {}
    for line in path.read_text("utf-8").splitlines():
        row = json.loads(line)
        if row["group"] != group:
            continue
        raw = np.array(row["points"], dtype=np.float64)
        ident = row["case"]
        assert row["instance_sha256"] == instance_hash(raw) and ident not in found
        found[ident] = raw
    assert len(found) == {"lilim-100": 56, "lilim-200": 60}[group]
    return found


def public(actor, model, choice, args):
    points = public_inputs(args.public, args.group)
    by_size = {}
    for case, xy in points.items():
        n = len(xy) - 1
        assert n % 2 == 0
        by_size.setdefault(n, []).append(case)
    routes = {}
    lengths = {}
    resource = {}
    for nodes, cases in sorted(by_size.items()):
        xy = np.stack([isotropic_normalize(points[case]) for case in cases])
        raw = np.stack([points[case] for case in cases])
        pu, _, stats = predict(
            actor, model, xy, BUDGETS, choice, args.batch, 516485, score_coords=raw
        )
        for case, seq in zip(cases, pu, strict=True):
            routes[case] = seq
            lengths[case] = [valid_length(points[case], r) for r in seq]
        resource[nodes] = stats
    ids = sorted(routes)
    lengths = np.asarray([lengths[k] for k in ids])
    assert np.all(np.diff(lengths, axis=-1) <= 1e-5)
    write_routes(
        args.output / "routes.jsonl.gz",
        ids,
        [points[k] for k in ids],
        [routes[k] for k in ids],
        lengths,
        args.group,
    )
    return dict(
        cases=len(ids),
        customers=sorted(by_size),
        means=lengths.mean(0).tolist(),
        resource_by_size=resource,
        normalization="subtract per-axis minima and divide by the maximum axis range",
        objective="single-vehicle pickup-and-delivery precedence, original coordinate lengths",
    )


def synthetic(actor, model, choice, args):
    dist, number = args.group.split("-")
    n = int(number)
    assert n in SIZES + TRANSFER
    if n in TRANSFER:
        count = min(args.cases, 256)
    else:
        count = args.cases
    assert 1 <= count <= 10000
    xy = synthetic_set(dist, n, count)
    route, length, resource = predict(actor, model, xy, BUDGETS, choice, args.batch, 516485)
    ids = [f"{args.group}-{i:05d}" for i in range(len(xy))]
    write_routes(args.output / "routes.jsonl.gz", ids, xy, route, length, args.group)
    print("official", args.group, length.mean(0).tolist(), flush=True)
    stats = {}
    if args.profile_cases:
        for batch in (1, args.batch):
            for b in BUDGETS:
                torch.cuda.empty_cache()
                _, _, resources = predict(
                    actor, model, xy[: args.profile_cases], (b,), choice, batch, 516485
                )
                stats[f"{batch}/{b}"] = resources
    return dict(
        cases=len(xy),
        customers=n,
        means=length.mean(0).tolist(),
        resource=resource,
        profile_cases=args.profile_cases,
        profiles=stats,
    )


def main(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    actor, model, metadata = load_unified(args.weights, dev)
    weight = sha(args.weights)
    args.output.mkdir(parents=True, exist_ok=False)
    common = dict(
        weight=weight,
        hardware=torch.cuda.get_device_name(),
        budget_convention="Greedy incumbent plus 1280 or 12800 stochastic complete routes",
        evaluation_seed=516485,
        dtype="float32 with high matmul precision; float64 Euclidean objective",
    )
    if args.policy is None:
        assert args.data is not None and args.group is None and args.cases <= 1024
        outcome = calibration(actor, model, metadata, args)
    else:
        assert args.group is not None
        spec = json.loads(args.policy.read_bytes())
        assert spec["weight"] == weight and spec["budgets"] == list(BUDGETS)
        choice = spec["selected"]
        if args.group.startswith("lilim"):
            assert args.public is not None
            outcome = public(actor, model, choice, args)
        else:
            outcome = synthetic(actor, model, choice, args)
        outcome.update(group=args.group, budgets=BUDGETS, settings=choice, policy=sha(args.policy))
    report = dict(common, **outcome)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("weights", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("data", "public", "policy"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--group")
    p.add_argument("--cases", type=int, default=128)
    p.add_argument("--samples", type=int, default=12800)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--profile-cases", type=int, default=0)
    main(p.parse_args())
