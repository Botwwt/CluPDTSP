"""Learn a precedence-constrained request-and-gap decoder from teacher tours."""

from argparse import ArgumentParser
from functools import partial
import json
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .fit_factored import rollout
from .fit_pdp20 import encode, sha
from .instances import generate, instance_hash, synthetic_set
from .successor_value import distmat, read_model


class GapCache(NamedTuple):
    points: torch.Tensor
    distance: torch.Tensor
    partners: torch.Tensor
    edge_from: torch.Tensor
    edge_to: torch.Tensor
    positions: torch.Tensor
    key: torch.Tensor
    query: torch.Tensor
    priority: torch.Tensor


class PairGap(nn.Module):
    """Predict a new request and two ordered gaps in the current partial tour."""

    def __init__(self, encoder_width):
        super().__init__()
        self.node = nn.Sequential(
            nn.LayerNorm(encoder_width + 10),
            nn.Linear(encoder_width + 10, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
        )
        self.pair = nn.Sequential(nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 64))
        self.key = nn.Linear(64, 32)
        self.query = nn.Linear(64, 32)
        self.priority = nn.Linear(64, 1)
        self.edge_from = nn.Linear(64, 48)
        self.edge_to = nn.Linear(64, 48)
        self.geometry = nn.Linear(10, 48)
        self.arc = nn.Sequential(nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1))
        self.position = nn.Linear(64, 3)

    def prepare(self, h, xy, distance):
        ids = torch.arange(xy.shape[1], device=xy.device)
        pairs = (len(ids) - 1) // 2
        mates = torch.cat((ids[:1], ids[pairs + 1 :], ids[1 : pairs + 1]))
        role = F.one_hot((ids > 0).long() + (ids > pairs).long(), num_classes=3).to(xy.dtype)
        scales = torch.stack(
            (distance[:, :, 0], distance[:, ids, mates], distance[:, 0, mates]), -1
        )
        visible = torch.cat(
            (
                xy - xy.mean(1, keepdim=True),
                xy[:, mates] - xy,
                scales,
                role.expand(len(xy), -1, -1),
            ),
            -1,
        )
        nodes = self.node(torch.cat((h, visible), -1))
        paired = self.pair(torch.cat((nodes[:, 1 : pairs + 1], nodes[:, pairs + 1 :]), -1))
        return GapCache(
            xy,
            distance,
            mates,
            self.edge_from(nodes),
            self.edge_to(nodes),
            self.position(nodes) * 0.022,
            self.key(paired) / pairs,
            self.query(paired).transpose(1, 2) / 32**0.5,
            self.priority(paired).squeeze(-1),
        )

    def arc_cost(self, f, src, dst):
        src, dst = torch.broadcast_tensors(src, dst)
        batch = torch.arange(len(f.points), device=src.device).reshape(-1, *(1,) * (src.dim() - 1))
        u, v = f.partners[src], f.partners[dst]
        xy, d = f.points, f.distance
        length = d[batch, src, dst]
        cross = torch.stack(
            (
                length,
                d[batch, src, v],
                d[batch, u, dst],
                d[batch, u, v],
                d[batch, src, 0],
                d[batch, dst, 0],
            ),
            -1,
        )
        visible = torch.cat(
            (xy[batch, dst] - xy[batch, src], xy[batch, v] - xy[batch, dst], cross), -1
        )
        edge = f.edge_from[batch, src] + f.edge_to[batch, dst] + self.geometry(visible)
        return length + self.arc(edge).squeeze(-1) * 0.16

    @staticmethod
    def priority_logits(f, active):
        pooled = active.to(f.key.dtype).bmm(f.key)
        return (pooled.bmm(f.query) + f.priority[:, None]).masked_fill(active, -torch.inf)

    @staticmethod
    def positional(f, index, gap_basis):
        row = torch.arange(len(f.points), device=index.device)[:, None]
        return (f.positions[row, index][..., None, :] * gap_basis).sum(-1)


def edge_set(route, pickup, delivery):
    left, right = route[..., :-1], route[..., 1:]
    p = pickup[..., None].expand_as(left)
    d = delivery[..., None].expand_as(left)
    return torch.stack((left, left, p, left, d, p), -1), torch.stack(
        (right, p, right, d, right, d), -1
    )


def gap_scores(edge, p_bias, d_bias):
    prev, into_p, out_of_p, into_d, out_of_d, pair = edge.unbind(-1)
    pickup = -(into_p + out_of_p - prev) + p_bias
    delivery = -(into_d + out_of_d - prev) + d_bias
    joint = -(into_p + pair + out_of_d - prev) + p_bias + d_bias
    return pickup, delivery, joint


def exclusive_right(values, *, maximum=False):
    source = values.flip(-1)
    reduce = source.cummax(-1).values if maximum else source.logcumsumexp(-1)
    return F.pad(reduce.flip(-1)[..., 1:], (0, 1), value=-torch.inf)


def gap_basis(positions, denominator):
    rank = positions / denominator
    return torch.stack((rank, rank.square(), torch.sin(rank * torch.pi)), -1)


def gumbel(shape, device, generator):
    return (
        -torch.rand(shape, device=device, generator=generator).clamp_min_(1e-12).log().neg().log()
    )


def put_pair(route, gp, gd, pickup, delivery):
    grid = torch.arange(route.shape[-1] + 2, device=route.device)
    p = gp[..., None] + 1
    d = gd[..., None] + 2
    source = (grid - (grid > p).long() - (grid > d).long()).clamp_max(route.shape[-1] - 1)
    result = route.gather(-1, source)
    return torch.where(
        grid == p, pickup[..., None], torch.where(grid == d, delivery[..., None], result)
    )


@torch.inference_mode()
def draw(
    actor,
    model,
    xy,
    samples,
    generator,
    temperature,
    *,
    priority_temperature=0.65,
    learned_scale=1.0,
):
    if not 0 <= learned_scale <= 1:
        raise ValueError("learned_scale must be in [0, 1]")
    batch, nodes = xy.shape[:2]
    pairs = (nodes - 1) // 2
    rows = torch.arange(batch, device=xy.device)
    ids = torch.arange(nodes, device=xy.device)
    distance = distmat(xy)
    cache = model.prepare(actor.encode_nodes(xy)[0], xy, distance)
    if learned_scale:
        arc = model.arc_cost(cache, ids[None, :, None].expand(batch, -1, -1), ids[None, None, :])
        arc = distance.lerp(arc, learned_scale)
    else:
        arc = distance
    active = torch.zeros((batch, samples + 1, pairs), device=xy.device, dtype=torch.bool)
    route = torch.zeros((batch, samples + 1, 2), device=xy.device, dtype=torch.long)
    a = rows[:, None, None]
    for t in range(pairs):
        prior = model.priority_logits(cache, active)
        if samples:
            pair = (
                prior + priority_temperature * gumbel(prior.shape, xy.device, generator)
            ).argmax(-1)
            pair[:, 0] = prior[:, 0].argmax(-1)
        else:
            pair = prior.argmax(-1)
        pickup, delivery = pair + 1, pair + 1 + pairs
        if t:
            left, right = route[..., :-1], route[..., 1:]
            pu, de = pickup[..., None], delivery[..., None]
            edges = torch.stack(
                (
                    arc[a, left, right],
                    arc[a, left, pu],
                    arc[a, pu, right],
                    arc[a, left, de],
                    arc[a, de, right],
                    arc[a, pu, de].expand_as(left),
                ),
                -1,
            )
            grid = torch.arange(left.shape[-1], device=xy.device)
            basis = gap_basis(grid, max(1, left.shape[-1] - 1))
            p_bias = model.positional(cache, pickup, basis) * learned_scale
            d_bias = model.positional(cache, delivery, basis) * learned_scale
            p, d, same = gap_scores(edges, p_bias, d_bias)
            best = torch.maximum(p[:, :1] + exclusive_right(d[:, :1], maximum=True), same[:, :1])
            if samples:
                marginal = torch.logaddexp(
                    p / temperature + exclusive_right(d / temperature), same / temperature
                )
                gp = (marginal + gumbel(p.shape, xy.device, generator)).argmax(-1)
                gp[:, 0] = best[:, 0].argmax(-1)
            else:
                gp = best.argmax(-1)
            conditional = (p.gather(-1, gp[..., None]) + d).masked_fill(
                grid < gp[..., None], -torch.inf
            )
            conditional = torch.where(grid == gp[..., None], same, conditional)
            if samples:
                gd = (conditional + temperature * gumbel(d.shape, xy.device, generator)).argmax(-1)
                gd[:, 0] = conditional[:, 0].argmax(-1)
            else:
                gd = conditional.argmax(-1)
        else:
            gp = gd = torch.zeros_like(pair)
        route = put_pair(route, gp, gd, pickup, delivery)
        active.scatter_(-1, pair[..., None], True)
    assert active.all()
    return route


def train(model, actor, config, args, dev):
    labels = np.load(args.data)
    points = torch.as_tensor(labels["coords"], device=dev)
    partials = torch.as_tensor(labels["partials"], device=dev)
    active = torch.as_tensor(labels["active"], device=dev)
    actions = torch.as_tensor(labels["actions"], device=dev)
    p = config["size"] // 2
    assert partials.shape == (len(points), 2, p, 2 * p + 2)
    hidden = encode(actor, points)
    dist = torch.cat([distmat(part) for part in points.split(512)])
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.steps, eta_min=args.lr / 12)
    rng = torch.Generator(device=dev).manual_seed(117893)
    grid = torch.arange(2 * p - 1, device=dev)
    rows = torch.arange(args.batch, device=dev)
    clock = perf_counter()
    history = []
    for step in range(1, args.steps + 1):
        case = torch.randint(len(points), (args.batch,), device=dev, generator=rng)
        tape = torch.randint(2, (args.batch,), device=dev, generator=rng)
        pos = torch.randint(p, (args.batch,), device=dev, generator=rng)
        route = partials[case, tape, pos, :-2].long()
        served = active[case, tape, pos, None]
        pair, gp, gd = actions[case, tape, pos].long().unbind(-1)
        pu, de = pair + 1, pair + 1 + p
        cache = model.prepare(hidden[case], points[case], dist[case])
        ranking = model.priority_logits(cache, served).squeeze(1)
        select = F.cross_entropy(ranking, pair)
        src, dst = edge_set(route, pu, de)
        energy = model.arc_cost(cache, src, dst)
        basis = gap_basis(grid, pos[:, None].clamp_min(1) * 2)[:, None]
        p_bias = model.positional(cache, pu[:, None], basis).squeeze(1)
        d_bias = model.positional(cache, de[:, None], basis).squeeze(1)
        prediction = gap_scores(energy, p_bias, d_bias)
        masked = [
            (value / args.teacher_temperature).masked_fill(grid > 2 * pos[:, None], -1e4)
            for value in prediction
        ]
        p_score, d_score, same = masked
        joint = torch.logaddexp(p_score + exclusive_right(d_score), same)
        label = torch.where(gp == gd, same[rows, gp], p_score[rows, gp] + d_score[rows, gd])
        placement = (joint.logsumexp(-1) - label).mean()
        loss = placement + args.priority_weight * select
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        optim.step()
        scheduler.step()
        if step % 1000 == 0 or step == args.steps:
            row = dict(
                step=step,
                loss=float(loss.detach()),
                placement=float(placement.detach()),
                priority=float(select.detach()),
                elapsed_seconds=perf_counter() - clock,
            )
            history.append(row)
            print(json.dumps(row), flush=True)
    return history


def main(args):
    torch.set_num_threads(4)
    torch.manual_seed(17)
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    actor, cfg, parent = read_model(args.checkpoint, dev)
    model = PairGap(cfg["width"]).to(dev)
    args.output.mkdir(parents=True, exist_ok=False)
    hist = train(model, actor, cfg, args, dev)
    details = dict(
        parent=parent,
        data=sha(args.data),
        seed=17,
        steps=args.steps,
        batch=args.batch,
        learning_rate=args.lr,
        teacher_temperature=args.teacher_temperature,
        priority_weight=args.priority_weight,
        hardware=torch.cuda.get_device_name(),
        history=hist,
    )
    torch.save(dict(pair_gap=model.state_dict(), metadata=details), args.output / "weights.pt")
    if args.validation:
        size = cfg["size"]
        dist = cfg["distribution"]
        seed = [161779130, size, int(dist == "uniform")]
        xy = generate(np.random.default_rng(seed), args.validation, size, dist)
        ids = set(map(instance_hash, xy))
        assert ids.isdisjoint(map(instance_hash, synthetic_set(dist, size)))
        assert ids.isdisjoint(map(instance_hash, np.load(args.data)["coords"]))
        outcomes = []
        for tau in args.temperatures:
            for scale in (0.0, 0.45, 1.0):
                runner = partial(draw, priority_temperature=0.65, learned_scale=scale)
                _, length, resources = rollout(
                    actor,
                    model.eval(),
                    xy,
                    (0, args.samples),
                    tau,
                    args.validation_batch,
                    109328,
                    draw_routes=runner,
                )
                row = dict(
                    temperature=tau,
                    learned_scale=scale,
                    means=length.mean(0).tolist(),
                    resources=resources,
                )
                outcomes.append(row)
                print(json.dumps(row), flush=True)
        details["validation"] = dict(
            seed=seed, cases=len(xy), samples=args.samples, outcomes=outcomes
        )
    (args.output / "report.json").write_text(json.dumps(details, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("checkpoint", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.0015)
    p.add_argument("--teacher-temperature", type=float, default=0.035)
    p.add_argument("--priority-weight", type=float, default=0.50)
    p.add_argument("--validation", type=int, default=384)
    p.add_argument("--validation-batch", type=int, default=16)
    p.add_argument("--samples", type=int, default=1280)
    p.add_argument("--temperatures", type=float, nargs="+", default=(0.01, 0.018, 0.026))
    main(p.parse_args())
