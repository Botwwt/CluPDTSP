"""Learn continuation values for legal successor states of the CAADRL decoder."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .construction import CAADRL, route_lengths
from .instances import generate


class RequestStates:
    """Enumerate legal states for offline supervision and move updates."""

    def __init__(self, pairs, device):
        self.pairs = pairs
        self.nodes = 2 * pairs + 1
        base = 3 ** torch.arange(pairs, device=device)
        states = torch.arange(3**pairs, device=device)
        self.status = states[:, None] // base % 3
        pickup, delivery = (self.status >= k for k in (1, 2))
        self.eligible = torch.cat(
            (
                torch.zeros_like(pickup[:, :1]),
                ~pickup,
                pickup & ~delivery,
            ),
            dim=-1,
        )
        self.last_allowed = torch.cat(
            (
                (states == 0)[:, None],
                pickup & ~delivery,
                delivery,
            ),
            dim=-1,
        )
        self.step = torch.cat((base[:1] * 0, base, base))
        self.next = torch.where(self.eligible, states[:, None] + self.step, 0)
        self.depths = [states[self.status.sum(dim=-1) == k] for k in range(2 * pairs - 1, -1, -1)]
        self.nodes_index = torch.arange(self.nodes, device=device)

    def exact(self, dist):
        values = dist.new_empty((dist.size(0), len(self.status), self.nodes))
        values[:, -1] = dist[:, :, 0]
        for states in self.depths:
            following = values[:, self.next[states], self.nodes_index]
            following = following.masked_fill(~self.eligible[states], torch.inf)
            values[:, states] = (dist[:, None, :, :] + following[:, :, None, :]).amin(-1)
        return values


class SuccessorValue(nn.Module):
    """Score each action from its learned post-decision request representation."""

    def __init__(self, encoder_width, width=64):
        super().__init__()
        self.node = nn.Sequential(
            nn.LayerNorm(encoder_width), nn.Linear(encoder_width, width), nn.SiLU()
        )
        self.pair = nn.Linear(2 * width, width, bias=False)
        self.status = nn.Embedding(3, width)
        self.geometry = nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, width))
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.readout = nn.Sequential(
            nn.Linear(3 * width + 3, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        self.scale = width**-0.5

    def prepare(self, encoded, distances, pairs):
        h = self.node(encoded)
        pickups, deliveries = slice(1, pairs + 1), slice(pairs + 1, None)
        pair = self.pair(torch.cat((h[:, pickups], h[:, deliveries]), -1))
        ii = torch.arange(1, pairs + 1, device=encoded.device)
        between = distances[:, ii, ii + pairs]
        static = torch.stack((between, distances[:, 0, pickups], distances[:, 0, deliveries]), -1)
        geometry = self.geometry(
            torch.cat(
                (
                    distances[:, :, pickups, None],
                    distances[:, :, deliveries, None],
                    static[:, None].expand(-1, encoded.size(1), -1, -1),
                ),
                -1,
            )
        )
        return h, pair, geometry

    def forward(self, prepared, post, distance_to_depot, *, conditioned=True):
        h, pair, geometry = prepared
        query = self.query(h)
        # Each candidate attends to requests in the state left after that visit.
        status = post if conditioned else torch.zeros_like(post)
        tokens = F.silu(pair[:, None, None] + geometry[:, None] + self.status(status))
        pending = status != 2
        attention = (self.key(tokens) * query[:, None, :, None]).sum(-1) * self.scale
        safe = pending | ~pending.any(-1, keepdim=True)
        weights = attention.masked_fill(~safe, -torch.inf).softmax(-1)
        context = (tokens * weights[..., None]).sum(-2)
        # A second, unweighted pool preserves request counts and short-range detail.
        mean = (tokens * pending[..., None]).sum(-2) / pending.sum(-1, keepdim=True).clamp_min(1)
        count = status.shape[-1]
        fractions = torch.stack(
            (
                (status == 0).sum(-1) / count,
                (status == 1).sum(-1) / count,
                distance_to_depot[:, None].expand_as(status[..., 0]),
            ),
            -1,
        )
        endpoint = h[:, None].expand(*context.shape)
        result = self.readout(torch.cat((endpoint, mean, context, fractions), -1)).squeeze(-1)
        # Returning directly to the depot is the next action when no request remains.
        return torch.where((post == 2).all(-1), distance_to_depot[:, None], result)


def read_model(path, device):
    with path.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    payload = torch.load(path, map_location=device, weights_only=True)
    config = payload["config"]
    assert config["method"] == "CAADRL" and config["variant"] == "full"
    model = CAADRL("full", config["width"], config["layers"], config["heads"]).to(device)
    key = next(k for k in ("model", "state_dict", "model_state") if k in payload)
    model.load_state_dict(payload[key])
    model.requires_grad_(False).eval()
    return model, config, digest


def instances(distribution, count, seed, device):
    return torch.as_tensor(
        generate(np.random.default_rng(seed), count, 10, distribution),
        dtype=torch.float32,
        device=device,
    )


def distmat(coords):
    return torch.cdist(coords, coords, compute_mode="donot_use_mm_for_euclid_dist")


@torch.no_grad()
def supervision(model, cases, states):
    enc, distances, values = [], [], []
    for xy in cases.split(256):
        d = distmat(xy)
        enc.append(model.encode_nodes(xy)[0])
        distances.append(d)
        values.append(states.exact(d))
    return tuple(torch.cat(parts) for parts in (enc, distances, values))


def train_head(data, states, width, updates, device, *, conditioned):
    encoded, distance, exact = data
    model = SuccessorValue(width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, eta_min=0.00015)
    generator = torch.Generator(device=device).manual_seed(99107)
    arange = torch.arange(384, device=device)
    samples = 384
    for update in range(1, updates + 1):
        rows = torch.randint(len(encoded), (samples,), device=device, generator=generator)
        state = torch.randint(
            len(states.status) - 1, (samples,), device=device, generator=generator
        )
        last = (
            torch.rand((samples, states.nodes), device=device, generator=generator)
            .masked_fill(~states.last_allowed[state], -1)
            .argmax(-1)
        )
        successor = states.next[state]
        eligible = states.eligible[state]
        d = distance[rows]
        true_v = exact[rows[:, None], successor, states.nodes_index]
        prepared = model.prepare(encoded[rows], d, states.pairs)
        predicted = model(
            prepared, states.status[successor][:, None], d[:, :, 0], conditioned=conditioned
        ).squeeze(1)
        edge = d[arange, last]
        target = (-(edge + true_v) / 0.06).masked_fill(~eligible, -torch.inf).softmax(-1)
        logits = (-(edge + predicted) / 0.06).masked_fill(~eligible, -1e4)
        rank_loss = -(target * logits.log_softmax(-1)).sum(-1).mean()
        error = F.smooth_l1_loss(predicted, true_v, reduction="none", beta=0.15)
        loss = rank_loss + 2.0 * (error * eligible).sum() / eligible.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if update in (updates // 2, updates):
            print(
                f"conditioned={conditioned} update {update}/{updates}: loss={loss.item():.4f}",
                flush=True,
            )
    return model.eval()


@torch.inference_mode()
def sample_routes(actor, model, xy, count, rng, *, conditioned):
    d = distmat(xy)
    encoded = actor.encode_nodes(xy)
    cache = actor.encode(xy, encoded_nodes=encoded)
    pairs = (xy.size(1) - 1) // 2
    node_ids = torch.arange(xy.size(1), device=xy.device)
    increments = torch.cat(
        (
            node_ids.new_zeros((1, pairs)),
            torch.eye(pairs, device=xy.device, dtype=torch.long).repeat(2, 1),
        )
    )
    prepared = model.prepare(encoded[0], d, pairs) if model else None
    state = torch.zeros((len(xy), count, pairs), device=xy.device, dtype=torch.long)
    first = last = torch.zeros(state.shape[:2], device=xy.device, dtype=torch.long)
    batch = torch.arange(len(xy), device=xy.device)[:, None]
    routes = [last]
    for depth in range(2 * pairs):
        pending = state == 0
        finite = torch.cat((torch.zeros_like(pending[..., :1]), pending, state == 1), dim=-1)
        base = actor.probabilities(cache, first, last, ~finite)
        if model:
            after = (state[..., None, :] + increments).clamp_max(2)
            v = model(prepared, after, d[:, :, 0], conditioned=conditioned)
            edge = d[batch, last]
            logit = -(edge + v) / 0.08 + 0.15 * base.clamp_min(1e-12).log()
            probabilities = logit.masked_fill(~finite, -torch.inf).softmax(-1)
        else:
            probabilities = base
        draws = torch.rand(probabilities.shape, device=xy.device, generator=rng)
        idx = probabilities.clamp_min(1e-20).log() - (-draws.clamp_min(1e-20).log()).log()
        idx = idx.masked_fill(~finite, -torch.inf).argmax(-1)
        idx[:, 0] = probabilities[:, 0].argmax(-1)
        routes.append(idx)
        state = state + increments[idx]
        first = idx if depth == 0 else first
        last = idx
    routes.append(torch.zeros_like(last))
    paths = torch.stack(routes, -1)
    order = paths[..., :-1].argsort(-1)
    assert bool((paths[..., :-1].sort(-1).values == node_ids).all().item())
    assert bool((order[..., 1 : pairs + 1] < order[..., pairs + 1 :]).all().item())
    return route_lengths(xy, paths)


@torch.inference_mode()
def evaluate(actor, learned, static, xyz, states, budget, file):
    allvals = {}
    resources = {}
    device = xyz.device
    for i, (name, model, conditioned) in enumerate(
        (
            ("base", None, False),
            ("static", static, False),
            ("successor", learned, True),
        )
    ):
        rng = torch.Generator(device=device).manual_seed(73179)
        observed = []
        # Warm the model with a representative batch before timing the cohort.
        sample_routes(actor, model, xyz[:12], budget + 1, rng, conditioned=conditioned)
        rng.manual_seed(73179)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        for group in xyz.split(12):
            lengths = sample_routes(actor, model, group, budget + 1, rng, conditioned=conditioned)
            observed.append(torch.stack((lengths[:, 0], lengths.min(-1).values), -1).cpu())
        torch.cuda.synchronize()
        resources[name] = {
            "evaluation_seconds": perf_counter() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        allvals[name] = torch.cat(observed).numpy()
    truth = torch.cat(
        [states.exact(distmat(xy.double()))[:, 0, 0].cpu() for xy in xyz.split(128)]
    ).numpy()
    report = {}
    for name, vals in allvals.items():
        assert np.min(vals - truth[:, None]) > -4e-6
        report[name] = {
            label: {
                "mean": float(vals[:, i].mean(dtype=float)),
                "mean_gap_to_optimum_percent": float(
                    100 * (vals[:, i].mean(dtype=float) / truth.mean() - 1)
                ),
                "optimal_count": int((abs(vals[:, i] - truth) < 2e-6).sum()),
            }
            for i, label in enumerate(("greedy", str(budget)))
        }
    np.savez_compressed(file, exact=truth, **allvals)
    return report, resources


def execute(args):
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(17)
    device = torch.device("cuda")
    states = RequestStates(5, device)
    out = args.output
    out.mkdir(exist_ok=True)
    actor, config, digest = read_model(args.checkpoint, device)
    assert config["size"] == 10 and config["distribution"] == args.distribution
    started = perf_counter()
    train = instances(args.distribution, args.train, 344247109, device)
    labels = supervision(actor, train, states)
    head = train_head(labels, states, config["width"], args.updates, device, conditioned=True)
    torch.manual_seed(17)
    static = train_head(labels, states, config["width"], args.updates, device, conditioned=False)
    training_s = perf_counter() - started
    validation = instances(args.distribution, args.cases, 344247113, device)
    report, resources = evaluate(
        actor, head, static, validation, states, args.budget, out / "lengths.npz"
    )
    metrics = dict(
        distribution=args.distribution,
        cases=args.cases,
        train=args.train,
        updates=args.updates,
        parent=digest,
        offline_train_seed=344247109,
        validation_seed=344247113,
        training_seconds=training_s,
        hardware=torch.cuda.get_device_name(),
        parameters=sum(p.numel() for p in head.parameters()),
        outcomes=report,
        resources=resources,
    )
    (out / "summary.json").write_text(json.dumps(metrics, indent=2) + "\n", "utf-8")
    torch.save(
        {"successor": head.state_dict(), "static": static.state_dict(), "metrics": metrics},
        out / "weights.pt",
    )
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--distribution", choices=("uniform", "clustered"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=int, default=16384)
    parser.add_argument("--updates", type=int, default=1200)
    parser.add_argument("--cases", type=int, default=512)
    parser.add_argument("--budget", type=int, default=128)
    execute(parser.parse_args())
