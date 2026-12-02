"""Train a factored successor-value and directed-edge CAADRL decoder."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .construction import route_lengths
from .fit_pdp20 import eligibility, encode, sha
from .instances import generate, instance_hash, synthetic_set
from .sample_policy import paths_length
from .successor_value import distmat, read_model


class Factors(NamedTuple):
    pending: torch.Tensor
    returning: torch.Tensor
    queries: torch.Tensor
    offsets: torch.Tensor
    departures: torch.Tensor
    arrivals: torch.Tensor
    partners: torch.Tensor


class FactoredValue(nn.Module):
    """Combine a post-action request pool and a learned directed transition."""

    def __init__(self, encoder_width, width=48):
        super().__init__()
        self.width = width
        self.node = nn.Sequential(
            nn.LayerNorm(encoder_width + 10),
            nn.Linear(encoder_width + 10, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
        )
        self.moments = nn.Sequential(nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 2 * width))
        self.query = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, width))
        self.offset = nn.Linear(64, 1)
        self.departures = nn.Linear(64, 48)
        self.arrivals = nn.Linear(64, 48)
        self.geometry = nn.Linear(10, 48)
        self.transition = nn.Sequential(nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))
        self.scale = width**-0.5

    def prepare(self, h, xy, d):
        ids = torch.arange(xy.shape[1], device=xy.device)
        pairs = (len(ids) - 1) // 2
        partners = torch.cat((ids[:1], ids[pairs + 1 :], ids[1 : pairs + 1]))
        roles = F.one_hot((ids > 0).long() + (ids > pairs).long(), num_classes=3).to(xy.dtype)
        centered = xy - xy.mean(1, keepdim=True)
        displacement = xy[:, partners] - xy
        radius = torch.stack((d[:, :, 0], d[:, ids, partners], d[:, 0, partners]), -1)
        features = torch.cat((h, centered, displacement, radius, roles.expand(len(xy), -1, -1)), -1)
        z = self.node(features)
        key = torch.cat((z[:, 1 : pairs + 1], z[:, pairs + 1 :]), -1)
        pending, returning = (self.moments(key) / pairs).chunk(2, -1)
        query = self.query(z) * self.scale
        update = torch.cat((torch.zeros_like(pending[:, :1]), returning - pending, -returning), 1)
        offsets = self.offset(z).squeeze(-1) + (query * update).sum(-1) + d[:, :, 0]
        return Factors(
            pending,
            returning,
            query.transpose(1, 2),
            offsets,
            self.departures(z),
            self.arrivals(z),
            partners,
        )

    @staticmethod
    def aggregate(f, status):
        return status.eq(0).to(f.pending.dtype).bmm(f.pending) + status.eq(1).to(
            f.returning.dtype
        ).bmm(f.returning)

    def edge_scores(self, f, xy, distance, last):
        idx = torch.arange(len(xy), device=xy.device)[:, None]
        partner = f.partners[last]
        delta = xy[:, None] - xy[idx, last, None]
        length = distance[idx, last]
        cross = torch.stack(
            (
                length,
                distance[idx, last][..., f.partners],
                distance[idx, partner],
                distance[idx, partner][..., f.partners],
            ),
            -1,
        )
        to_partner = xy[:, f.partners] - xy
        destination = distance[:, None, :, 0].expand_as(length)
        origin = distance[idx, last, 0, None].expand_as(length)
        geometry = torch.cat(
            (
                delta,
                to_partner[:, None].expand_as(delta),
                cross,
                origin[..., None],
                destination[..., None],
            ),
            -1,
        )
        vector = f.departures[idx, last, None] + f.arrivals[:, None] + self.geometry(geometry)
        return self.transition(vector).squeeze(-1) * 0.14

    def future(self, f, pooled, remaining, depot_distance):
        estimate = pooled.bmm(f.queries) + f.offsets[:, None]
        return torch.where(remaining[..., None] == 1, depot_distance[:, None], estimate)


@torch.inference_mode()
def draw(actor, model, xy, samples, generator, temperature):
    nodes = xy.shape[1]
    pairs = (nodes - 1) // 2
    batch = len(xy)
    distance = distmat(xy)
    f = model.prepare(actor.encode_nodes(xy)[0], xy, distance)
    ids = torch.arange(nodes, device=xy.device).expand(batch, -1)
    edge = model.edge_scores(f, xy, distance, ids) + distance
    indices = torch.arange(batch, device=xy.device)[:, None]
    pair_index = (torch.arange(nodes, device=xy.device) - 1).remainder(pairs)
    changes = torch.cat(
        (torch.zeros_like(f.pending[:, :1]), f.returning - f.pending, -f.returning), 1
    )
    status = torch.zeros((batch, samples + 1, pairs), dtype=torch.uint8, device=xy.device)
    pool = f.pending.sum(1, keepdim=True).expand(-1, samples + 1, -1)
    last = torch.zeros(status.shape[:2], device=xy.device, dtype=torch.long)
    path = [last]
    for position in range(nodes - 1):
        legal = eligibility(status)
        if position == nodes - 2:
            score = -(distance[indices, last] + distance[:, None, :, 0])
        else:
            score = -(pool.bmm(f.queries) + f.offsets[:, None] + edge[indices, last])
        score = score.masked_fill(~legal, -torch.inf)
        if samples:
            u = torch.rand(score.shape, device=xy.device, generator=generator).clamp_min_(1e-12)
            nxt = (score - temperature * u.log().neg().log()).argmax(-1)
            nxt[:, 0] = score[:, 0].argmax(-1)
        else:
            nxt = score.argmax(-1)
        status.scatter_add_(
            -1, pair_index[nxt][..., None], torch.ones_like(nxt[..., None], dtype=status.dtype)
        )
        pool = pool + changes[indices, nxt]
        path.append(nxt)
        last = nxt
    assert status.eq(2).all()
    path.append(torch.zeros_like(last))
    return torch.stack(path, -1)


def load_training(data_path, actor, cfg, dev):
    data = np.load(data_path)
    keys = ("coords", "states", "last", "values")
    points, states, last, values = (torch.as_tensor(data[name], device=dev) for name in keys)
    p = cfg["size"] // 2
    ids = torch.arange(p, device=dev)
    if states.dim() == 2:
        states = (states[..., None] // (3**ids) % 3).to(torch.uint8)
        expert = torch.zeros_like(last)
    else:
        expert = torch.as_tensor(data["teacher_next"], device=dev)
    assert states.shape == (*last.shape, p)
    assert values.shape == (*last.shape, 2 * p + 1)
    dist = torch.cat([distmat(part) for part in points.split(512)])
    hidden = encode(actor, points)
    return points, hidden, dist, states, last, values, expert


def train(model, actor, cfg, args, dev):
    points, hidden, distance, states, last, values, expert = load_training(
        args.data, actor, cfg, dev
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.steps, eta_min=args.lr / 12
    )
    random = torch.Generator(device=dev).manual_seed(400775)
    indices = torch.arange(args.batch, device=dev)
    begin = perf_counter()
    history = []
    for step in range(1, args.steps + 1):
        case = torch.randint(len(points), (args.batch,), device=dev, generator=random)
        slot = torch.randint(states.shape[1], (args.batch,), device=dev, generator=random)
        status = states[case, slot, None]
        xy, h, dist = points[case], hidden[case], distance[case]
        endpoint = last[case, slot, None].long()
        remaining = (2 - status).sum(-1)
        factors = model.prepare(h, xy, dist)
        prediction = model.future(
            factors, model.aggregate(factors, status), remaining, dist[:, :, 0]
        ).squeeze(1)
        edge = dist[indices, endpoint[:, 0]]
        correction = model.edge_scores(factors, xy, dist, endpoint).squeeze(1)
        correction = correction.masked_fill(remaining == 1, 0)
        valid = eligibility(status[:, 0])
        target = values[case, slot]
        oracle = (-(edge + target) / args.teacher_temperature).masked_fill(~valid, -1e4)
        logits = (-(edge + prediction + correction) / args.teacher_temperature).masked_fill(
            ~valid, -1e4
        )
        logprob = logits.log_softmax(-1)
        ranking = -(oracle.softmax(-1) * logprob).sum(-1).mean()
        teacher = expert[case, slot].long()
        demo = teacher.ne(0)
        imitation = -(logprob[indices, teacher].masked_fill(~demo, 0)).sum() / demo.sum().clamp_min(
            1
        )
        regression = (
            F.smooth_l1_loss(prediction, target, beta=0.22, reduction="none").masked_fill(~valid, 0)
        ).sum() / valid.sum()
        loss = ranking + args.imitation * imitation + 0.45 * regression
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        optimizer.step()
        scheduler.step()
        if step % 1000 == 0 or step == args.steps:
            row = dict(
                step=step,
                loss=float(loss.detach()),
                ranking=float(ranking.detach()),
                imitation=float(imitation.detach()),
                regression=float(regression.detach()),
                norm=float(norm),
                elapsed_seconds=perf_counter() - begin,
            )
            print(json.dumps(row), flush=True)
            history.append(row)
            if not np.isfinite(row["loss"]):
                raise RuntimeError("Non-finite training loss")
    return history


@torch.inference_mode()
def rollout(
    actor, model, xy, budgets, temperature, batch_size, seed, *, draw_routes=draw, score_coords=None
):
    device = next(actor.parameters()).device
    points = torch.as_tensor(xy, device=device)
    objective = (
        points if score_coords is None else torch.as_tensor(score_coords, device=points.device)
    )
    random = torch.Generator(device=points.device).manual_seed(seed)
    for _ in range(2):
        draw_routes(actor, model, points[:batch_size], budgets[-1], random, temperature)
    random.manual_seed(seed)
    on_cuda = device.type == "cuda"
    if on_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    times, selected = [], []
    for group, geometry in zip(points.split(batch_size), objective.split(batch_size), strict=True):
        before = perf_counter()
        routes = draw_routes(actor, model, group, budgets[-1], random, temperature)
        raw = route_lengths(geometry, routes)
        choices = torch.stack([raw[:, : k + 1].argmin(-1) for k in budgets], -1)
        selected.append(
            routes[torch.arange(len(group), device=points.device)[:, None], choices].cpu().numpy()
        )
        times.append(perf_counter() - before)
    routes = np.concatenate(selected)
    length = paths_length(xy if score_coords is None else score_coords, routes)
    return (
        routes,
        length,
        dict(
            batch=batch_size,
            total_seconds=sum(times),
            median_batch_seconds=float(np.median(times)),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if on_cuda else None,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if on_cuda else None,
        ),
    )


def validate(model, actor, cfg, args):
    group = cfg["distribution"]
    size = cfg["size"]
    seed = [186390217, size, int(group == "uniform")]
    cases = generate(np.random.default_rng(seed), args.validation, size, group)
    ids = set(map(instance_hash, cases))
    assert ids.isdisjoint(map(instance_hash, synthetic_set(group, size)))
    assert ids.isdisjoint(map(instance_hash, np.load(args.data)["coords"]))
    outcomes = []
    budgets = (0, min(1280, args.samples), args.samples)
    for tau in args.temperatures:
        _, length, resource = rollout(
            actor, model, cases, budgets, tau, args.validation_batch, 55443
        )
        row = dict(temperature=tau, means=length.mean(0).tolist(), resources=resource)
        print(group, size, json.dumps(row), flush=True)
        outcomes.append(row)
    return dict(
        seed=seed,
        cases=len(cases),
        budgets=budgets,
        outcomes=outcomes,
        selected=min(outcomes, key=lambda r: r["means"][-1]),
    )


def main(args):
    torch.set_num_threads(4)
    torch.manual_seed(17)
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    actor, cfg, parent = read_model(args.checkpoint, dev)
    model = FactoredValue(cfg["width"], args.width).to(dev)
    args.output.mkdir(parents=True, exist_ok=False)
    history = train(model, actor, cfg, args, dev)
    meta = dict(
        parent=parent,
        data=sha(args.data),
        steps=args.steps,
        batch=args.batch,
        learning_rate=args.lr,
        teacher_temperature=args.teacher_temperature,
        imitation=args.imitation,
        width=args.width,
        seed=17,
        hardware=torch.cuda.get_device_name(),
        history=history,
    )
    torch.save(dict(factors=model.state_dict(), metadata=meta), args.output / "weights.pt")
    meta["validation"] = validate(model.eval(), actor, cfg, args)
    (args.output / "report.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("checkpoint", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--imitation", type=float, default=0.8)
    p.add_argument("--teacher-temperature", type=float, default=0.045)
    p.add_argument("--validation", type=int, default=384)
    p.add_argument("--validation-batch", type=int, default=12)
    p.add_argument("--samples", type=int, default=1280)
    p.add_argument("--temperatures", type=float, nargs="+", default=(0.019, 0.028, 0.04))
    main(p.parse_args())
