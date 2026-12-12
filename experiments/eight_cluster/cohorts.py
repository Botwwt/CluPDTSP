"""Mixed-role synthetic PDP configurations with independently generated held-out cases."""

from dataclasses import dataclass
from math import ceil, sqrt

import numpy as np

from instances import generate, synthetic_set


@dataclass(frozen=True)
class Cohort:
    name: str
    customers: int
    clusters: int
    layout: str


TRAIN = tuple(Cohort(f"{layout}-{size}", size, 2 if layout == "clustered" else 1, layout)
              for layout in ("clustered", "uniform") for size in (10, 20, 40, 80)) + tuple(
    Cohort(f"mixed-{k}-{size}", size, k, "mixed")
    for k in (3, 4, 6) for size in (40, 80)
)

HELD_OUT = TRAIN[:8] + (
    Cohort("mixed-3-40", 40, 3, "mixed"),
    Cohort("mixed-3-80", 80, 3, "mixed"),
    Cohort("mixed-4-80", 80, 4, "mixed"),
    Cohort("mixed-6-80", 80, 6, "mixed"),
    Cohort("mixed-5-80", 80, 5, "mixed"),
    Cohort("mixed-8-80", 80, 8, "mixed"),
    Cohort("mixed-8-200", 200, 8, "mixed"),
    Cohort("symmetric-4-80", 80, 4, "symmetric"),
    Cohort("overlap-4-80", 80, 4, "overlap"),
)


def layout(rng, clusters, family):
    if family == "symmetric":
        angles = 2 * np.pi * np.arange(clusters) / clusters
        centers = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    else:
        side = ceil(sqrt(clusters))
        grid = np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2)
        centers = grid[rng.choice(len(grid), size=clusters, replace=False)] + rng.uniform(-0.12, 0.12, (clusters, 2))
    angle = rng.uniform(0, 2 * np.pi)
    matrix = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    centers = (centers - centers.mean(axis=0)) @ matrix
    centers = 0.5 + 0.34 * centers / np.abs(centers).max()
    delta = centers[:, None] - centers[None, :]
    distance = np.linalg.norm(delta, axis=-1)
    np.fill_diagonal(distance, np.inf)
    return centers, distance.min(axis=1)


def mixed_cases(rng, spec, count, *, min_per_role=2):
    pairs = spec.customers // 2
    k = spec.clusters
    if min_per_role < 1 or pairs < min_per_role * k:
        raise ValueError("Not enough pickup and delivery nodes for the requested cluster support")
    xy = np.empty((count, spec.customers + 1, 2), dtype=np.float32)
    truth = np.empty((count, spec.customers), dtype=np.int32)
    for i in range(count):
        centers, separation = layout(rng, k, spec.layout)
        proportions = rng.uniform(0.65, 1.65, k)
        proportions /= proportions.sum()
        anchor_roles = np.repeat(np.arange(k), min_per_role)
        for role in range(2):
            tags = np.concatenate((anchor_roles, rng.choice(k, pairs - len(anchor_roles), p=proportions)))
            rng.shuffle(tags)
            truth[i, role * pairs:(role + 1) * pairs] = tags
        tags = truth[i]
        if spec.layout == "overlap":
            radius = separation * rng.uniform(0.26, 0.36, k)
            offset = rng.standard_normal((spec.customers, 2)) * radius[tags, None]
        else:
            radius = separation * rng.uniform(0.085, 0.195, k)
            offset = rng.standard_normal((spec.customers, 2)) * radius[tags, None]
            lengths = np.linalg.norm(offset, axis=-1)
            offset *= np.minimum(1, 0.40 * separation[tags] / np.maximum(lengths, 1e-8))[:, None]
        xy[i, 0] = rng.random(2)
        xy[i, 1:] = np.clip(centers[tags] + offset, 0, 1)
    return xy, truth


def train_cases(spec, rng, count):
    if spec.layout in {"clustered", "uniform"}:
        return generate(rng, count, spec.customers, spec.layout)
    return mixed_cases(rng, spec, count)[0]


def held_out_cases(spec, count):
    if spec.layout in {"clustered", "uniform"}:
        reference = synthetic_set(spec.layout, spec.customers, count, split="test")
        labels = np.zeros((count, spec.customers), dtype=np.int32)
        if spec.layout == "clustered":
            labels[:, spec.customers // 2:] = 1
        return reference, labels
    seed = np.random.SeedSequence([930581, spec.customers, spec.clusters, sum(map(ord, spec.layout))])
    return mixed_cases(np.random.default_rng(seed), spec, count)


def validation_cases(spec, count):
    if spec.layout in {"clustered", "uniform"}:
        return synthetic_set(spec.layout, spec.customers, count, split="validation")
    seed = np.random.SeedSequence([629043, spec.customers, spec.clusters, sum(map(ord, spec.layout))])
    return mixed_cases(np.random.default_rng(seed), spec, count)[0]
