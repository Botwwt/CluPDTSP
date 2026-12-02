"""Fit one CAADRL encoder and pair decoder across problem sizes and generators."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from .construction import CAADRL
from .fit_pair_gap import PairGap, edge_set, exclusive_right, gap_basis, gap_scores
from .fit_pdp20 import encode
from .successor_value import distmat, read_model


class TrainingSet(NamedTuple):
    xy: torch.Tensor
    h: torch.Tensor
    d: torch.Tensor
    partial: torch.Tensor
    active: torch.Tensor
    action: torch.Tensor


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def make_data(path, device, actor):
    with np.load(path) as arrays:
        xy, partial, active, action = (
            torch.as_tensor(arrays[key], device=device)
            for key in ("coords", "partials", "active", "actions")
        )
    pairs = (xy.shape[1] - 1) // 2
    assert partial.shape == (len(xy), 2, pairs, 2 * pairs + 2)
    h = encode(actor, xy)
    d = torch.cat([distmat(part) for part in xy.split(512)])
    return TrainingSet(xy, h, d, partial, active, action)


def losses(actor, data, rng, batch_size, device, teacher_temperature):
    xy, h, d, partial, active, action = data
    pairs = (xy.shape[1] - 1) // 2
    case = torch.randint(len(xy), (batch_size,), device=device, generator=rng)
    tape = torch.randint(2, (batch_size,), device=device, generator=rng)
    pos = torch.randint(pairs, (batch_size,), device=device, generator=rng)
    route = partial[case, tape, pos, :-2].long()
    present = active[case, tape, pos, None]
    order, gp, gd = action[case, tape, pos].long().unbind(-1)
    pickup, delivery = order + 1, order + 1 + pairs
    cache = actor.prepare(h[case], xy[case], d[case])
    choose = F.cross_entropy(actor.priority_logits(cache, present).squeeze(1), order)
    src, dst = edge_set(route, pickup, delivery)
    energy = actor.arc_cost(cache, src, dst)
    grid = torch.arange(2 * pairs - 1, device=device)
    basis = gap_basis(grid, 2 * pos[:, None].clamp_min(1))[:, None]
    p_bias = actor.positional(cache, pickup[:, None], basis).squeeze(1)
    d_bias = actor.positional(cache, delivery[:, None], basis).squeeze(1)
    scores = gap_scores(energy, p_bias, d_bias)
    p, d, same = (
        (x / teacher_temperature).masked_fill(grid > 2 * pos[:, None], -1e4) for x in scores
    )
    marginal = torch.logaddexp(p + exclusive_right(d), same)
    rows = torch.arange(batch_size, device=device)
    label = torch.where(gp == gd, same[rows, gp], p[rows, gp] + d[rows, gd])
    place = (marginal.logsumexp(-1) - label).mean()
    return choose, place


def fit(actor, model, args, device):
    info = json.loads((args.data / "labels.json").read_bytes())
    expected = {f"{d}-{s:03d}" for d in ("clustered", "uniform") for s in (10, 20, 40, 80)}
    assert {r["group"] for r in info} == expected
    training = []
    for row in info:
        path = args.data / row["name"]
        assert sha(path) == row["sha256"]
        labels = make_data(path, device, actor)
        assert len(labels.xy) == row["cases"]
        training.append(labels)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.steps, eta_min=args.lr / 12
    )
    random = torch.Generator(device=device).manual_seed(501271)
    mixer = np.random.default_rng(17)
    begin = perf_counter()
    history = []
    tally = {r["group"]: 0 for r in info}
    metrics = torch.zeros((len(info), 2), device=device)
    observations = torch.zeros((len(info), 1), device=device)
    for step in range(1, args.steps + 1):
        if (step - 1) % len(training) == 0:
            permutation = mixer.permutation(len(training))
        group = int(permutation[(step - 1) % len(training)])
        priority, place = losses(
            model, training[group], random, args.batch, device, args.teacher_temperature
        )
        result = place + 0.5 * priority
        optimizer.zero_grad(set_to_none=True)
        result.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        schedule.step()
        tally[info[group]["group"]] += 1
        metrics[group] += torch.stack((priority.detach(), place.detach()))
        observations[group] += 1
        if step % 1000 == 0 or step == args.steps:
            summary = (metrics / observations.clamp_min(1)).cpu().numpy()
            if not np.isfinite(summary).all():
                raise RuntimeError("Non-finite training loss")
            row = dict(
                step=step,
                elapsed_seconds=perf_counter() - begin,
                losses={k: v for k, v in zip(tally, summary.tolist(), strict=True)},
            )
            print(json.dumps(row), flush=True)
            history.append(row)
            metrics.zero_()
            observations.zero_()
    assert max(tally.values()) - min(tally.values()) <= 1
    return dict(
        labels=info, updates=tally, history=history, training_seconds=perf_counter() - begin
    )


def load_unified(path, device):
    data = torch.load(path, map_location=device, weights_only=True)
    cfg = data["encoder"]
    actor = CAADRL("full", cfg["width"], cfg["layers"], cfg["heads"]).to(device)
    missing, unexpected = actor.load_state_dict(data["encoder_weights"], strict=False)
    assert not unexpected and all(
        name.startswith(
            ("first_path.", "last_path.", "keys.", "values.", "last_role.", "pool_role.")
        )
        for name in missing
    )
    actor.requires_grad_(False).eval()
    head = PairGap(cfg["width"]).to(device).eval()
    head.load_state_dict(data["head"])
    return actor, head, data["metadata"]


def main(args):
    torch.manual_seed(17)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    actor, cfg, parent = read_model(args.parent, dev)
    model = PairGap(cfg["width"]).to(dev)
    init = torch.load(args.initialize, map_location=dev, weights_only=True)
    assert init["metadata"]["parent"] == parent
    model.load_state_dict(init["pair_gap"])
    args.output.mkdir(exist_ok=False, parents=True)
    trained = fit(actor, model, args, dev)
    metadata = dict(
        parent=parent,
        initial_head=sha(args.initialize),
        seed=17,
        steps=args.steps,
        batch=args.batch,
        learning_rate=args.lr,
        teacher_temperature=args.teacher_temperature,
        priority_loss_weight=0.5,
        hardware=torch.cuda.get_device_name(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        **trained,
    )
    active_prefix = ("embedding.", "depot.", "encoder.")
    paired = dict(
        encoder={name: cfg[name] for name in ("width", "layers", "heads")},
        encoder_weights={
            k: v for k, v in actor.state_dict().items() if k.startswith(active_prefix)
        },
        head=model.state_dict(),
        metadata=metadata,
    )
    torch.save(paired, args.output / "unified.pt")
    (args.output / "training.json").write_text(json.dumps(metadata, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("parent", "initialize", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--steps", type=int, default=12800)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--lr", type=float, default=0.0012)
    p.add_argument("--teacher-temperature", type=float, default=0.035)
    main(p.parse_args())
