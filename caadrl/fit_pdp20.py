"""Fit and validate the CAADRL successor-value decoder on exact PDP20 states."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from .construction import route_lengths
from .instances import generate, valid_length
from .successor_value import RequestStates, SuccessorValue, distmat, read_model


class Prepared(NamedTuple):
    endpoints: torch.Tensor
    vectors: torch.Tensor
    action_changes: torch.Tensor
    depot_distance: torch.Tensor
    count_changes: torch.Tensor


class PooledValue(SuccessorValue):
    """Reuse a shared active-pair pool when an action changes one request."""

    def prepare(self, encoded, distance, pairs):
        endpoints, pair, geometry = super().prepare(encoded, distance, pairs)
        base = pair[:, None] + geometry
        token = F.silu(base[..., None, :] + self.status.weight[:2])
        query = self.query(endpoints)
        mass = (self.key(token) * query[:, :, None, None]).sum(-1) * self.scale
        mass = (mass - mass.amax(dim=(-1, -2), keepdim=True)).exp()[..., None]
        packed = torch.cat((token, token * mass, mass), -1)
        position = torch.arange(pairs, device=encoded.device)
        a = packed[:, 1 + position, position, 1] - packed[:, 1 + position, position, 0]
        b = -packed[:, 1 + pairs + position, position, 1]
        deltas = torch.cat((torch.zeros_like(a[:, :1]), a, b), 1)
        indicators = distance.new_tensor([[0, 0], [-1, 1], [0, -1]])
        roles = torch.cat((position[:1] * 0, position * 0 + 1, position * 0 + 2))
        shape = packed.shape
        return Prepared(
            endpoints,
            packed.permute(0, 2, 3, 1, 4).reshape(shape[0], 2 * pairs, -1),
            deltas,
            distance[:, :, 0],
            indicators[roles],
        )

    def forward(self, prepared, status):
        # All hypothetical successors share the pre-action sum. Update only
        # the contribution of the request corresponding to each candidate.
        members = torch.stack((status == 0, status == 1), -1)
        pooled = members.flatten(2).to(prepared.vectors.dtype).bmm(prepared.vectors)
        pooled = (
            pooled.unflatten(-1, prepared.action_changes.shape[1:])
            + prepared.action_changes[:, None]
        )
        raw, weighted, mass = pooled.split(
            [prepared.endpoints.shape[-1], prepared.endpoints.shape[-1], 1], -1
        )
        counts = members.sum(-2)[:, :, None].to(raw.dtype) + prepared.count_changes[None, None]
        count = counts.sum(-1, keepdim=True)
        near = raw / count.clamp_min(1)
        attention = weighted / mass.clamp_min(1e-9)
        attention = torch.where(count > 0, attention, 0)
        near = torch.where(count > 0, near, 0)
        depot = prepared.depot_distance[:, None].expand_as(counts[..., 0])
        features = torch.cat(
            (
                prepared.endpoints[:, None].expand_as(near),
                near,
                attention,
                counts / status.size(-1),
                depot[..., None],
            ),
            -1,
        )
        out = self.readout(features).squeeze(-1)
        return torch.where(count[..., 0] == 0, depot, out)


def eligibility(status):
    pending = status == 0
    return torch.cat((torch.zeros_like(pending[..., :1]), pending, status == 1), -1)


@torch.inference_mode()
def encode(actor, points):
    return torch.cat([actor.encode_nodes(x)[0] for x in points.split(256)])


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def assert_pooling(model, base, hidden, distance):
    case = hidden[:5]
    d = distance[:5]
    p = (case.shape[1] - 1) // 2
    z = torch.randint(0, 3, (5, 4, p), device=hidden.device)
    offset = torch.cat(
        (
            torch.zeros((1, p), device=hidden.device, dtype=z.dtype),
            torch.eye(p, device=hidden.device, dtype=z.dtype).repeat(2, 1),
        )
    )
    regular = base(base.prepare(case, d, p), (z[:, :, None] + offset).clamp_max(2), d[:, :, 0])
    result = model(model.prepare(case, d, p), z)
    # Scores for masked actions are never used.
    assert (regular - result).masked_select(eligibility(z)).abs().max() < 1e-4


def fit(args, actor, config, device):
    data = np.load(args.data)
    width = config["width"]
    model = PooledValue(width).to(device)
    initial = SuccessorValue(width).to(device)
    if args.initialize is not None:
        weights = torch.load(args.initialize, map_location=device, weights_only=True)["successor"]
        model.load_state_dict(weights)
    initial.load_state_dict(model.state_dict())
    points = torch.as_tensor(data["coords"], device=device)
    hidden = encode(actor, points)
    dist = torch.cat([distmat(a) for a in points.split(512)])
    assert_pooling(model, initial, hidden, dist)
    samples = torch.as_tensor(data["states"], device=device, dtype=torch.long)
    last = torch.as_tensor(data["last"], device=device, dtype=torch.long)
    values = torch.as_tensor(data["values"], device=device)
    p = config["size"] // 2
    bit = 3 ** torch.arange(p, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.updates, eta_min=args.lr / 10
    )
    random = torch.Generator(device=device).manual_seed(437110)
    ids = torch.arange(args.batch, device=device)
    started = perf_counter()
    for i in range(1, args.updates + 1):
        case = torch.randint(0, len(points), (args.batch,), device=device, generator=random)
        state = torch.randint(0, samples.shape[1], (args.batch,), device=device, generator=random)
        state_vector = (samples[case, state, None] // bit % 3)[:, None]
        d = dist[case]
        pred = model(model.prepare(hidden[case], d, p), state_vector).squeeze(1)
        legal = eligibility(state_vector[:, 0])
        targets = values[case, state]
        edge = d[ids, last[case, state]]
        gold = (-(edge + targets) / args.teacher_temperature).masked_fill(~legal, -1e4)
        logits = (-(edge + pred) / args.teacher_temperature).masked_fill(~legal, -1e4)
        rank_loss = -(gold.softmax(-1) * logits.log_softmax(-1)).sum(-1).mean()
        regression = F.smooth_l1_loss(pred, targets, beta=0.22, reduction="none")
        loss = rank_loss + (regression * legal).sum() / legal.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if i % 500 == 0 or i == args.updates:
            print(
                f"update {i}/{args.updates} loss {float(loss):.5f} "
                f"rank {float(rank_loss):.5f} elapsed {perf_counter() - started:.2f}s",
                flush=True,
            )
    return model.eval(), perf_counter() - started


@torch.inference_mode()
def draw(actor, model, xy, budget, rng, temperature, prior):
    size = xy.shape[1] - 1
    pairs = size // 2
    n = len(xy)
    d = distmat(xy)
    embedded = actor.encode_nodes(xy)
    cache = actor.encode(xy, encoded_nodes=embedded)
    prepared = model.prepare(embedded[0], d, pairs) if model is not None else None
    status = torch.zeros((n, budget + 1, pairs), device=xy.device, dtype=torch.long)
    node_map = torch.cat(
        (
            torch.zeros(1, device=xy.device, dtype=torch.long),
            torch.arange(pairs, device=xy.device).repeat(2),
        )
    )
    first = last = torch.zeros(status.shape[:2], device=xy.device, dtype=torch.long)
    batches = torch.arange(n, device=xy.device)[:, None]
    path = [last]
    for i in range(size):
        legal = eligibility(status)
        old = actor.probabilities(cache, first, last, ~legal)
        if model is None:
            score = old.clamp_min(1e-30).log()
        else:
            cost = d[batches, last] + model(prepared, status)
            score = -cost / temperature + prior * old.clamp_min(1e-12).log()
        score.masked_fill_(~legal, -torch.inf)
        u = torch.rand(score.shape, device=xy.device, generator=rng).clamp_min_(1e-12)
        selected = (score - u.log().neg().log()).argmax(-1)
        selected[:, 0] = score[:, 0].argmax(-1)
        pair = node_map[selected].unsqueeze(-1)
        status.scatter_add_(-1, pair, torch.ones_like(pair))
        first = selected if i == 0 else first
        last = selected
        path.append(last)
    path.append(torch.zeros_like(last))
    routes = torch.stack(path, -1)
    assert (status == 2).all()
    return routes


@torch.inference_mode()
def validate(args, actor, model, cfg, device):
    size = cfg["size"]
    distribution = cfg["distribution"]
    dev = [407233019, size, 0 if distribution == "clustered" else 1]
    points = generate(np.random.default_rng(dev), args.validation, size, distribution)
    cases = torch.as_tensor(points, device=device)
    original = RequestStates(size // 2, device)
    optimal = torch.cat(
        [original.exact(distmat(a.double()))[:, 0, 0].cpu() for a in cases.split(8)]
    ).numpy()
    report = {}
    for policy, tau, prior in [
        (None, 0.08, 0.15),
        (model, 0.055, 0.10),
        (model, 0.08, 0.10),
        (model, 0.12, 0.10),
        (model, 0.08, 0),
    ]:
        name = "parent" if policy is None else f"tau{tau}-prior{prior}"
        rng = torch.Generator(device=device).manual_seed(44213)
        buffer = []
        started = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for batch in cases.split(12):
            routes = draw(actor, policy, batch, args.candidates, rng, tau, prior)
            length = route_lengths(batch, routes)
            subset = torch.stack((length[:, 0], length.min(-1).values), -1)
            selection = torch.stack(
                (routes[:, 0], routes[torch.arange(len(batch), device=device), length.argmin(-1)]),
                1,
            )
            offset = sum(t.shape[0] for t in buffer)
            actual = np.array(
                [
                    [valid_length(p, r) for r in bundle]
                    for p, bundle in zip(
                        points[offset : offset + len(batch)], selection.cpu().numpy(), strict=True
                    )
                ]
            )
            assert np.max(abs(actual - subset.cpu().numpy())) < 4e-6
            buffer.append(actual)
        result = np.concatenate(buffer)
        assert (result >= optimal[:, None] - 1e-9).all()
        row = dict(
            mean=result.mean(0).tolist(),
            gap_vs_exact=(100 * (result.mean(0) / optimal.mean() - 1)).tolist(),
            optimal=(abs(result - optimal[:, None]) < 1e-7).sum(0).tolist(),
            elapsed_seconds=perf_counter() - started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        )
        report[name] = row
        print(name, json.dumps(row), flush=True)
    return dict(seed=dev, count=len(cases), candidates=args.candidates, outcomes=report)


def main(args):
    torch.set_num_threads(4)
    torch.manual_seed(17)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    actor, config, checkpoint = read_model(args.checkpoint, device)
    args.output.mkdir(exist_ok=True, parents=True)
    model, elapsed = fit(args, actor, config, device)
    params = dict(
        parent=checkpoint,
        labels=sha(args.data),
        initialize=sha(args.initialize) if args.initialize else None,
        updates=args.updates,
        batch=args.batch,
        learning_rate=args.lr,
        teacher_temperature=args.teacher_temperature,
        training_seconds=elapsed,
        hardware=torch.cuda.get_device_name(),
    )
    torch.save({"successor": model.state_dict(), "metadata": params}, args.output / "weights.pt")
    torch.set_float32_matmul_precision("highest")
    params["validation"] = validate(args, actor, model, config, device)
    (args.output / "report.json").write_text(json.dumps(params, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("checkpoint", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--initialize", type=Path)
    p.add_argument("--updates", type=int, default=3200)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--lr", type=float, default=0.0015)
    p.add_argument("--teacher-temperature", type=float, default=0.055)
    p.add_argument("--validation", type=int, default=512)
    p.add_argument("--candidates", type=int, default=128)
    main(p.parse_args())
