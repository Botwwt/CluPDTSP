"""Choose a single shared role-branch threshold from the existing teacher tours."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


def grouping_strength(coords):
    b, nodes, _ = coords.shape
    groups = coords[:, 1:].reshape(b, 2, (nodes - 1) // 2, 2)
    centers = groups.mean(2)
    spread = np.sqrt(np.square(groups - centers[:, :, None]).sum(-1).mean(-1)).sum(-1)
    return np.linalg.norm(centers[:, 0] - centers[:, 1], axis=-1) / np.maximum(spread, 1e-12)


def teachers(data):
    x = data["coords"]
    row = np.arange(len(x))
    n = (x.shape[1] - 1) // 2
    idx, j, k = data["actions"][:, 0, -1].astype(np.int64).T
    old = data["partials"][:, 0, -1, : 2 * n].astype(np.int64)
    p, d = j[:, None] + 1, k[:, None] + 2
    at = np.arange(2 * n + 2)[None, :]
    source = np.minimum(at - (at > p) - (at > d), old.shape[1] - 1)
    tour = np.where(
        at == p,
        idx[:, None] + 1,
        np.where(at == d, idx[:, None] + n + 1, old[row[:, None], source]),
    )
    assert (tour[:, 0] == 0).all() and (tour[:, -1] == 0).all()
    assert (np.sort(tour, axis=1) == np.r_[0, 0, np.arange(1, 2 * n + 1)]).all()
    assert (
        np.argsort(tour[:, :-1], axis=1)[:, 1 : n + 1]
        < np.argsort(tour[:, :-1], axis=1)[:, n + 1 :]
    ).all()
    role = tour[:, 1:-1] > n
    switches = (role[:, 1:] != role[:, :-1]).sum(-1)
    return x, switches == 1


def run(a):
    yfit = []
    xfit = []
    row_info = []
    for path in sorted(a.data.glob("pairs-*.npz")):
        with np.load(path) as data:
            x, y = teachers(data)
        xx = grouping_strength(x.astype(np.float64))
        with path.open("rb") as stream:
            key = file_digest(stream, "sha256").hexdigest()
        taken = ~(np.arange(len(x)) % 8 == 0)
        row_info.append((path.stem, key, xx[~taken], y[~taken]))
        xfit.append(xx[taken])
        yfit.append(y[taken])
    x, y = np.concatenate(xfit), np.concatenate(yfit)
    grid = np.arange(0.5, 3.005, 0.01)
    est = x[None, :] >= grid[:, None]
    # Balanced accuracy prevents a preference for the dominant ordering class.
    bal = ((est[:, y]).mean(-1) + (~est[:, ~y]).mean(-1)) / 2
    ties = grid[np.isclose(bal, bal.max(), rtol=0, atol=1e-12)]
    threshold = round(float(np.median(ties)), 4)
    outcomes = {}
    for name, key, xi, yi in row_info:
        pred = xi >= threshold
        outcomes[name] = dict(
            source=key,
            cases=len(yi),
            teacher_single=int(yi.sum()),
            selected=int(pred.sum()),
            correct=int((pred == yi).sum()),
        )
    data = dict(
        threshold=threshold, examples=len(y), balanced_accuracy=float(bal.max()), heldout=outcomes
    )
    a.output.write_text(json.dumps(data, indent=2) + "\n", "utf-8")
    print(
        "Shared role threshold from training only",
        threshold,
        "held-out rows",
        [(k, v["cases"], v["correct"]) for k, v in outcomes.items()],
        flush=True,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
