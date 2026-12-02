"""Shared inputs and independent route scoring for the PDTSP experiments."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np


DISTRIBUTIONS = ("clustered", "uniform")
TEST_SEED = 581733
VALIDATION_SEED = 481733


def generate(rng, count, customers, distribution):
    """Return [depot, pickups, paired deliveries] coordinates in [0, 1]^2."""
    if customers < 2 or customers % 2 or count < 1:
        raise ValueError("Expected a positive batch and an even customer count")
    xy = rng.random((count, customers + 1, 2), dtype=np.float32)
    if distribution == "uniform":
        return xy
    if distribution != "clustered":
        raise ValueError(f"Unknown distribution: {distribution}")
    midpoint = 1 + customers // 2
    for region, center in ((xy[:, 1:midpoint], 0.25), (xy[:, midpoint:], 0.75)):
        draws = rng.normal(center, 0.1, size=region.shape)
        outside = (draws < 0) | (draws > 1)
        while outside.any():
            draws[outside] = rng.normal(center, 0.1, size=int(outside.sum()))
            outside = (draws < 0) | (draws > 1)
        region[:] = draws
    return xy


def synthetic_set(distribution, customers, count=10_000, split="test"):
    # Generate a fixed full set before taking a subset so IDs always refer to
    # the same coordinates, independent of evaluation batch or subset size.
    seeds = {"test": TEST_SEED, "validation": VALIDATION_SEED}
    if not 1 <= count <= 10_000:
        raise ValueError("A synthetic subset must contain 1 to 10000 cases")
    rng = np.random.default_rng([seeds[split], customers, DISTRIBUTIONS.index(distribution)])
    return generate(rng, 10_000, customers, distribution)[:count].copy()


def instance_hash(xy):
    """The canonical node order defines the pairs, so coordinates identify both."""
    return sha256(np.asarray(xy, dtype="<f8", order="C").tobytes()).hexdigest()


def valid_length(xy, route):
    """Score a depot-closed route in double precision after checking every pair."""
    count = len(xy)
    route = np.asarray(route)
    if (
        route.shape != (count + 1,)
        or route.dtype.kind not in "iu"
        or route[0] != 0
        or route[-1] != 0
        or not np.array_equal(np.sort(route[:-1]), np.arange(count))
    ):
        raise ValueError("Route must visit every customer once and start/end at depot")
    positions = np.argsort(route[:-1])
    midpoint = 1 + (count - 1) // 2
    if np.any(positions[1:midpoint] >= positions[midpoint:]):
        raise ValueError("Route violates pickup-before-delivery precedence")
    return float(
        np.linalg.norm(np.diff(np.asarray(xy, dtype=np.float64)[route], axis=0), axis=1).sum()
    )


@dataclass(frozen=True)
class Case:
    case_id: str
    group: str
    xy: np.ndarray
    node_ids: tuple


def _parse_lilim(contents, name, group):
    lines = [line.split() for line in contents.decode("utf-8-sig").splitlines() if line.strip()]
    if len(lines[0]) != 3 or any(len(line) != 9 for line in lines[1:]):
        raise ValueError(f"Unexpected Li & Lim format in {name}")
    by_id = {int(row[0]): tuple(map(int, row[1:])) for row in lines[1:]}
    if len(by_id) != len(lines) - 1 or 0 not in by_id:
        raise ValueError(f"Missing depot or duplicate node ID in {name}")
    pickups = sorted(i for i, row in by_id.items() if row[2] > 0)
    deliveries = [by_id[i][7] for i in pickups]
    order = (0, *pickups, *deliveries)
    if len(order) != len(by_id) or set(order) != set(by_id):
        raise ValueError(f"Invalid pickup/delivery partition in {name}")
    for p, d in zip(pickups, deliveries, strict=True):
        pu, de = by_id[p], by_id[d]
        if pu[6] != 0 or de[7] != 0 or de[6] != p or pu[2] != -de[2]:
            raise ValueError(f"Inconsistent pair {p}, {d} in {name}")
    xy = np.array([by_id[i][:2] for i in order], dtype=np.float64)
    return Case(Path(name).stem.lower(), group, xy, order)


def lilim_cases(archive, group):
    with ZipFile(archive) as zf:
        cases = [
            _parse_lilim(zf.read(name), name, group)
            for name in zf.namelist()
            if name.lower().endswith(".txt")
        ]
    cases.sort(key=lambda case: case.case_id)
    if not cases or len({case.case_id for case in cases}) != len(cases):
        raise ValueError(f"Empty archive or duplicate case IDs: {archive}")
    return cases


def test_cases(archive100, archive200, per_cell):
    for size in (10, 20, 40, 80):
        for distribution in DISTRIBUTIONS:
            group = f"{distribution}-{size:03d}"
            if per_cell:
                for i, xy in enumerate(synthetic_set(distribution, size, per_cell)):
                    yield Case(f"{group}-{i:05d}", group, xy, tuple(range(size + 1)))
    for archive, size in ((archive100, "100"), (archive200, "200")):
        if archive:
            yield from lilim_cases(archive, "lilim-" + size)


def isotropic_normalize(xy):
    """Use one scale for both axes to preserve Euclidean tour rankings."""
    origin = xy.min(axis=0)
    scale = float(np.ptp(xy, axis=0).max())
    return ((xy - origin) / (scale or 1.0)).astype(np.float32)
