"""Fit one shared edge-support scorer on the archived teacher routes."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .fit_unified import load_unified
from .successor_value import distmat


class EdgeSupport(nn.Module):
    def __init__(self, width, learned=True):
        super().__init__()
        self.learned = learned
        self.node = nn.Linear(width, 24) if learned else None
        self.edge = nn.Sequential(
            nn.Linear(12 + (48 if learned else 0), 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, xy, h):
        b, n, _ = xy.shape
        cost = distmat(xy)
        ids = torch.arange(n, device=xy.device)
        nearest = cost.masked_fill(torch.eye(n, device=xy.device, dtype=torch.bool), torch.inf)
        rank = nearest.argsort(dim=-1, stable=True).argsort(dim=-1, stable=True).to(xy.dtype)
        sorted_distance = nearest.topk(2, dim=-1, largest=False).values
        local = sorted_distance.mean(-1).clamp_min(1e-6)
        scale = torch.sqrt(local[:, None, :] * local[:, :, None])
        delta = xy[:, None, :, :] - xy[:, :, None, :]
        center = xy[:, 1:].mean(1, keepdim=True)
        radial = torch.linalg.vector_norm(xy - center, dim=-1)
        depot = cost[:, 0]
        diag = (ids == 0).to(xy.dtype)
        shape = torch.stack(
            (
                (cost / scale).log1p(),
                torch.minimum(rank, rank.transpose(1, 2)).log1p(),
                torch.maximum(rank, rank.transpose(1, 2)).log1p(),
                delta[..., 0].abs() / scale,
                delta[..., 1].abs() / scale,
                radial[:, None, :] + radial[:, :, None],
                (radial[:, None, :] - radial[:, :, None]).abs(),
                depot[:, None, :] + depot[:, :, None],
                (depot[:, None, :] - depot[:, :, None]).abs(),
                (local[:, None, :] - local[:, :, None]).abs() / scale,
                (diag[:, None] + diag[None, :]).expand(b, -1, -1),
                (xy[:, None, :, 0] + xy[:, :, None, 0]) * 0.5,
            ),
            -1,
        )
        if self.node is not None:
            v = self.node(h)
            avg = (v[:, :, None] + v[:, None]) / 2
            change = (v[:, :, None] - v[:, None]).abs()
            shape = torch.cat((shape, avg, change), -1)
        return self.edge(shape).squeeze(-1)


def teacher_tours(data):
    xy = data["coords"]
    n = (xy.shape[1] - 1) // 2
    # Reconstruct the teacher route from the last recorded legal insertion.
    ix, gp, gd = data["actions"][:, 0, -1].astype(np.int64).T
    half = data["partials"][:, 0, -1, : 2 * n].astype(np.int64)
    p, d = gp[:, None] + 1, gd[:, None] + 2
    places = np.arange(2 * n + 2)[None]
    look = np.minimum(places - (places > p) - (places > d), half.shape[-1] - 1)
    paths = np.where(
        places == p,
        ix[:, None] + 1,
        np.where(places == d, ix[:, None] + n + 1, np.take_along_axis(half, look, axis=-1)),
    )
    assert (np.sort(paths, axis=-1) == np.r_[0, 0, np.arange(1, 2 * n + 1)]).all()
    return paths


@torch.no_grad()
def cache_cases(actor, folder, dev):
    result = {}
    for file in sorted(folder.glob("pairs-*.npz")):
        with np.load(file) as data:
            x = data["coords"]
            paths = teacher_tours(data)
        n = (x.shape[1] - 1) // 2
        take = np.r_[
            np.where(np.arange(len(x)) % 8 == 0)[0], np.where(np.arange(len(x)) % 8 != 0)[0][:2048]
        ]
        x = torch.tensor(x[take], device=dev)
        order = torch.tensor(paths[take], device=dev).long()
        val = (np.arange(len(paths)) % 8 == 0).sum()
        h = torch.cat([actor.encode_nodes(chunk)[0] for chunk in x.split(128)])
        axis = torch.arange(len(x), device=dev)[:, None]
        full = torch.zeros((len(x), 2 * n + 1, 2 * n + 1), device=dev, dtype=torch.bool)
        full[axis, order[:, :-1], order[:, 1:]] = True
        full[axis, order[:, 1:], order[:, :-1]] = True
        ids = torch.arange(n + 1, device=dev)
        role = torch.stack((ids, torch.where(ids > 0, ids + n, ids)))
        local = full[axis[:, :, None, None], role[None, :, :, None], role[None, :, None, :]]
        result[file.stem] = (x[:, role], h[:, role], local, val)
    return result


def loss_for(model, coords, h, label):
    x = coords.flatten(0, 1)
    z = h.flatten(0, 1)
    y = label.flatten(0, 1)
    assert x.shape[-2] == y.shape[-1]
    logits = model(x, z)
    n = y.shape[-1]
    i, j = torch.triu_indices(n, n, 1, device=y.device)
    pos = x.new_tensor((n + 1) / 2)
    return F.binary_cross_entropy_with_logits(logits[:, i, j], y[:, i, j].float(), pos_weight=pos)


def attachment(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fit(a):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(17)
    dev = torch.device("cuda")
    actor, head, _ = load_unified(a.parent, dev)
    data = cache_cases(actor, a.data, dev)
    width = next(iter(data.values()))[1].shape[-1]
    new = a.output
    new.mkdir(exist_ok=False)
    generator = torch.Generator(device=dev).manual_seed(61399784)
    net = EdgeSupport(width).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=0.00015)
    start = perf_counter()
    names = list(data)
    history = []
    for step in range(1, a.steps + 1):
        x, h, y, val = data[names[(step - 1) % len(names)]]
        index = torch.randint(val, len(x), (48,), generator=generator, device=dev)
        loss = loss_for(net, x[index], h[index], y[index])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        lr.step()
        if step % 200 == 0 or step == a.steps:
            with torch.no_grad():
                score = {
                    name: float(
                        torch.stack(
                            [
                                loss_for(net, z, g, d)
                                for z, g, d in zip(
                                    x[:v].split(64), h[:v].split(64), y[:v].split(64), strict=True
                                )
                            ]
                        ).mean()
                    )
                    for name, (x, h, y, v) in data.items()
                }
            values = dict(
                step=step,
                validation=score,
                cross_entropy=float(loss.detach()),
                elapsed=perf_counter() - start,
            )
            print(json.dumps(values), flush=True)
            history.append(values)
    checkpoint = new / "edge-support.pt"
    torch.save(
        dict(
            model=net.state_dict(),
            width=width,
            parent=attachment(a.parent),
            seed=17,
            steps=a.steps,
            history=history,
        ),
        checkpoint,
    )
    (new / "report.json").write_text(
        json.dumps(
            dict(
                checkpoint=attachment(checkpoint),
                parent=attachment(a.parent),
                steps=a.steps,
                history=history,
            ),
            indent=2,
        )
        + "\n",
        "utf8",
    )


@torch.inference_mode()
def priorities(actor, model, xy):
    b, n, _ = xy.shape
    requests = (n - 1) // 2
    ids = torch.arange(requests + 1, device=xy.device)
    pick = ids
    drop = torch.where(ids > 0, ids + requests, ids)
    h = actor.encode_nodes(xy)[0]
    role = torch.stack((pick, drop))
    scores = model(xy[:, role].flatten(0, 1), h[:, role].flatten(0, 1)).reshape(
        b, 2, requests + 1, requests + 1
    )
    return scores


def main():
    p = ArgumentParser()
    for name in ("parent", "data", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--steps", type=int, default=2400)
    fit(p.parse_args())


if __name__ == "__main__":
    main()
