"""Fused FP64 kernels for the open role-path insertion rule."""

import torch
import triton
import triton.language as tl


@triton.jit
def _minimum(a, i, b, j):
    less = (a < b) | ((a == b) & (i < j))
    return tl.where(less, a, b), tl.where(less, i, j)


@triton.jit
def _scan(
    D, Path, Owner, Best, Second, Index, k, N: tl.constexpr, GP: tl.constexpr, VP: tl.constexpr
):
    row = tl.program_id(0)
    visit = tl.program_id(1) * VP + tl.arange(0, VP)
    gap = tl.arange(0, GP)
    base = tl.load(Owner + row) * N * N
    u = tl.load(Path + row * (k + 1) + gap, gap < k, other=0)
    v = tl.load(Path + row * (k + 1) + gap + 1, gap < k, other=0)
    active = (gap[None, :] < k) & (visit[:, None] < N)
    a = tl.load(D + base + u[None, :] * N + visit[:, None], active, other=0.0)
    b = tl.load(D + base + visit[:, None] * N + v[None, :], active, other=0.0)
    c = tl.load(D + base + u * N + v, gap < k, other=0.0)
    score = tl.where(active, (a + b) - c[None, :], float("inf"))
    where = tl.broadcast_to(gap[None, :], (VP, GP))
    value, arg = tl.reduce((score, where), 1, _minimum)
    second = tl.min(tl.where(gap[None, :] != arg[:, None], score, float("inf")), 1)
    offset = row * N + visit
    tl.store(Best + offset, value, visit < N)
    tl.store(Second + offset, tl.where(k == 1, value, second), visit < N)
    tl.store(Index + offset, arg, visit < N)


@triton.jit
def _candidate(
    D,
    Path,
    Owner,
    Visit,
    Partial,
    Positions,
    Order,
    k,
    N: tl.constexpr,
    GP: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    ids = tl.arange(0, Block * GP)
    u = block * Block + ids // GP
    v = ids % GP
    keep = (u + 1 < v) & (v < k)
    base = tl.load(Owner + row) * N * N
    x = tl.load(Visit + row)
    a = tl.load(Path + row * (k + 1) + u, keep, other=0)
    b = tl.load(Path + row * (k + 1) + v, keep, other=0)
    c = tl.load(Path + row * (k + 1) + u + 1, keep, other=0)
    d = tl.load(Path + row * (k + 1) + v + 1, keep, other=0)
    old_a = tl.load(D + base + a * N + c, keep, other=0.0)
    old_b = tl.load(D + base + b * N + d, keep, other=0.0)
    take_a = tl.load(D + base + a * N + x, keep, other=0.0)
    take_b = tl.load(D + base + b * N + x, keep, other=0.0)
    after_a = tl.load(D + base + c * N + x, keep, other=0.0)
    after_b = tl.load(D + base + d * N + x, keep, other=0.0)
    begin = tl.load(D + base + a * N + b, keep, other=0.0)
    end = tl.load(D + base + c * N + d, keep, other=0.0)
    drop = old_a + old_b
    left = ((take_a + take_b) + end) - drop
    right = ((after_a + after_b) + begin) - drop
    cost, slot = tl.reduce(
        (tl.where(keep, tl.minimum(left, right), float("inf")), ids), 0, _minimum
    )
    target = row * tl.num_programs(1) + block
    tl.store(Partial + target, cost)
    tl.store(Positions + target, block * Block * k + (slot // GP) * k + slot % GP)
    tl.store(Order + target, tl.max(tl.where(ids == slot, (left <= right).to(tl.int32), 0), 0))


@triton.jit
def _resolve(
    Partial, Positions, Order, Best, Gap, L, H, Where, k, F: tl.constexpr, Block: tl.constexpr
):
    row = tl.program_id(0)
    t = tl.arange(0, Block)
    v = tl.load(Partial + row * F + t, t < F, other=float("inf"))
    value, where = tl.reduce((v, t), 0, _minimum)
    pos = tl.load(Positions + row * F + where)
    a, b = pos // k, pos % k
    take_first = tl.load(Order + row * F + where) > 0
    ordinary = tl.load(Best + row)
    fallback = tl.load(Gap + row)
    use = value < ordinary - 1e-12
    tl.store(L + row, tl.where(use, a, fallback))
    tl.store(H + row, tl.where(use, b, fallback))
    tl.store(Where + row, tl.where(use, tl.where(take_first, a, b), fallback))


def scan(distance, route, owner):
    n = distance.shape[-1]
    rows, nodes = route.shape
    k = nodes - 1
    cost = distance.new_empty((rows, n))
    second = torch.empty_like(cost)
    arg = torch.empty((rows, n), device=route.device, dtype=torch.long)
    _scan[(rows, triton.cdiv(n, 8))](
        distance,
        route,
        owner,
        cost,
        second,
        arg,
        k,
        n,
        triton.next_power_of_2(k),
        8,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return cost, second, arg


def patch(distance, route, owner, visit, best, gap):
    n = distance.shape[-1]
    rows, nodes = route.shape
    k = nodes - 1
    block = 8
    groups = triton.cdiv(k, block)
    cost = distance.new_empty((rows, groups))
    positions = torch.empty((rows, groups), device=route.device, dtype=torch.int32)
    orient = torch.empty_like(positions)
    lo = torch.empty_like(gap)
    hi = torch.empty_like(gap)
    target = torch.empty_like(gap)
    _candidate[(rows, groups)](
        distance,
        route,
        owner,
        visit,
        cost,
        positions,
        orient,
        k,
        n,
        triton.next_power_of_2(k),
        block,
        num_warps=4,
        enable_fp_fusion=False,
    )
    _resolve[(rows,)](
        cost,
        positions,
        orient,
        best,
        gap,
        lo,
        hi,
        target,
        k,
        groups,
        triton.next_power_of_2(groups),
        num_warps=1,
        enable_fp_fusion=False,
    )
    return lo, hi, target
