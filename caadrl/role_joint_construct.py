"""Jointly place new same-role visits before completing the full PDP route."""

import torch

from .fit_pair_gap import exclusive_right
from .role_exact_state import Anchors, close, members
from .role_prefix_union import reduce_prefixes
from .support_decode import real_distance


def insert(route, first, second, a, b):
    two = second is not None
    grid = torch.arange(route.shape[-1] + 1 + int(two), device=route.device)
    p = a[:, None] + 1
    take = (grid > p).long()
    if two:
        q = b[:, None] + 2
        take = take + (grid > q)
    source = (grid - take).clamp_max(route.shape[-1] - 1)
    current = route.gather(1, source)
    current = torch.where(grid == p, first[:, None], current)
    return torch.where(grid == q, second[:, None], current) if two else current


def all_visit_metrics(metric, route, owner):
    idx = torch.arange(metric.shape[-1], device=metric.device)
    left, right = route[:, :-1], route[:, 1:]
    at = owner[:, None, None]
    delta = (
        metric[at, left[..., None], idx]
        + metric[at, idx, right[..., None]]
        - metric[owner[:, None], left, right][..., None]
    )
    cost, where = delta.min(1)
    if len(left[0]) > 1:
        mask = torch.arange(len(left[0]), device=metric.device)[None, :, None] == where[:, None]
        alternate = delta.masked_fill(mask, torch.inf).amin(1)
    else:
        alternate = cost
    return cost, alternate, where, delta


def joint_order(metric, route, owner, delta, first, second):
    row = torch.arange(len(route), device=route.device)
    a, b = -delta[row, :, first], -delta[row, :, second]
    left, right = route[:, :-1], route[:, 1:]
    r = owner[:, None]
    chosen = []
    for x, y, u, v in ((first, second, a, b), (second, first, b, a)):
        shared = (
            metric[r, left, right]
            - metric[r, left, x[:, None]]
            - metric[r, x[:, None], y[:, None]]
            - metric[r, y[:, None], right]
        )
        score = torch.maximum(u + exclusive_right(v, maximum=True), shared)
        g = score.argmax(-1)
        attained = score[row, g]
        slots = torch.arange(len(left[0]), device=left.device)
        eligible = (u[row, g, None] + v).masked_fill(slots < g[:, None], -torch.inf)
        eligible = torch.where(slots == g[:, None], shared, eligible)
        h = eligible.argmax(-1)
        chosen.append((attained, g, h))
    win = chosen[1][0] > chosen[0][0]
    p, q = torch.where(win, second, first), torch.where(win, first, second)
    left = torch.where(win, chosen[1][1], chosen[0][1])
    right = torch.where(win, chosen[1][2], chosen[0][2])
    return p, q, left, right


def generated(metric, physical, bridges, tape, affinity, joint, scan=None):
    """Every insertion leaves existing visit order intact."""
    length, count, samples, n = tape.shape
    assert len(metric) == count and length == n
    owner = torch.arange(count, device=metric.device).repeat_interleave(samples)
    row = torch.arange(count * samples, device=metric.device)
    allowed = torch.eye(n, device=metric.device, dtype=torch.bool)
    unit = (
        physical[:, 1:, 1:]
        .masked_fill(allowed, torch.inf)
        .amin(-1)
        .median(-1)
        .values.clamp_min(0.001)
    )
    cross_temp = metric.new_tensor([0.027, 0.046, 0.081, 0.124])[row % samples % 4, None]
    temp = metric.new_tensor([0.24, 0.38, 0.58, 0.80])[row % samples % 4, None]
    scoring = (
        -(bridges - 0.22 * physical[:, 0, 1:])[:, None, :].expand(count, samples, n).flatten(0, 1)
    )
    last = (scoring / cross_temp - tape[0].flatten(0, 1).log()).argmax(-1) + 1
    route = torch.stack((torch.zeros_like(last), last), -1)
    mask = torch.zeros((len(row), n + 1), device=metric.device, dtype=torch.bool).scatter_(
        1, route, True
    )
    near = torch.minimum(physical[owner, 0], physical[owner, last])
    scales = unit[owner, None]
    while route.shape[-1] < n + 1:
        index = route.shape[-1] - 1
        if scan is not None and not joint:
            cost, alternate, gaps = scan(metric, route, owner)
        else:
            cost, alternate, gaps, delta = all_visit_metrics(metric, route, owner)
        rank = (
            (alternate - cost) / scales
            + 0.45 * (cost / scales).clamp_min(0).log1p()
            + 0.3 * (near / scales).log1p()
        )
        noise = tape[index].flatten(0, 1).log()
        first = (rank[:, 1:] / temp - noise).masked_fill(mask[:, 1:], -torch.inf).argmax(-1) + 1
        mask.scatter_(1, first[:, None], True)
        near = torch.minimum(near, physical[owner, first])
        if joint and index + 1 < n:
            close_to_first = physical[owner, first]
            preference = rank[:, 1:] / temp - 1.3 * (close_to_first[:, 1:] / scales).log1p()
            if affinity is not None:
                preference = preference + 0.37 * affinity[owner, first, 1:]
            extra = tape[index + 1].flatten(0, 1).log()
            second = (preference - extra).masked_fill(mask[:, 1:], -torch.inf).argmax(-1) + 1
            mask.scatter_(1, second[:, None], True)
            near = torch.minimum(near, physical[owner, second])
            p, q, a, b = joint_order(metric, route, owner, delta, first, second)
            route = insert(route, p, q, a, b)
        else:
            route = insert(route, first, None, gaps[row, first], None)
    assert mask.all()
    return route.view(count, samples, n + 1)


def anchors_from(paths, values):
    n = paths.shape[-1] - 1
    ids = torch.arange(1, n + 1, device=paths.device)[None, :, None]
    cost, which = values[:, None].masked_fill(ids != paths[:, :, -1][:, None], torch.inf).min(-1)
    where = which[..., None].expand(-1, -1, n + 1)
    return Anchors(cost, paths.gather(1, where)[..., 1:], which)


def infer(xy, affinity, draws, seed, chunk=64, joint=True, weight=0.24, scan=None):
    distance = real_distance(xy)
    physical = members(distance)
    n = (xy.shape[1] - 1) // 2
    bridge = distance[:, 1 : n + 1, n + 1 :]
    incoming = torch.stack((bridge.amin(-1), bridge.amin(-2)), 1).flatten(0, 1)
    # Effect of the shared scorer is controlled with the same exponential draws.
    metric = physical
    if affinity is not None:
        affinity = affinity.flatten(0, 1)
        eye = torch.eye(n, device=xy.device, dtype=torch.bool)
        unit = physical[:, 1:, 1:].masked_fill(eye, torch.inf).amin(-1).median(-1).values
        metric = physical - weight * unit[:, None, None] * affinity.sigmoid()
    rng = torch.Generator(device=xy.device).manual_seed(seed)
    collection = []
    for k in range(0, draws, chunk):
        r = min(chunk, draws - k)
        tape = torch.empty((n, len(physical), r, n), device=xy.device).exponential_(generator=rng)
        collection.append(generated(metric, physical, incoming, tape, affinity, joint, scan))
    routes = torch.cat(collection, dim=1)
    reduced = reduce_prefixes(physical, routes)
    return close(distance, anchors_from(reduced.routes, reduced.values))
