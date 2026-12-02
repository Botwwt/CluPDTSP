"""Exact cardinality-layer DP for an open role path with up to 20 customer visits."""

from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl

from .role_exact_state import Anchors, close


ROLE_CHUNK = 8


@triton.jit
def _pick(a, i, b, j):
    first = (a < b) | ((a == b) & (i < j))
    return tl.where(first, a, b), tl.where(first, i, j)


@triton.jit
def _layer(
    D,
    F,
    Subsets,
    width,
    N: tl.constexpr,
    Rows: tl.constexpr,
    Pred: tl.constexpr,
    Single: tl.constexpr,
):
    role = tl.program_id(1)
    flat = tl.program_id(0) * Rows + tl.arange(0, Rows)
    listed = flat // N
    tail = flat % N
    bits = tl.load(Subsets + listed, listed < width, other=0)
    prev = bits ^ (1 << tail)
    valid = (listed < width) & ((bits & (1 << tail)) > 0)
    role_d = role * (N + 1) * (N + 1)
    role_f = role * (1 << N) * N
    if Single:
        value = tl.load(D + role_d + tail + 1, valid, other=0.0)
    else:
        head = tl.arange(0, Pred)
        keep = valid[:, None] & (head[None, :] < N) & (((prev[:, None] >> head[None, :]) & 1) > 0)
        old = tl.load(F + role_f + prev[:, None] * N + head[None, :], keep, other=float("inf"))
        arc = tl.load(
            D + role_d + (head[:, None] + 1) * (N + 1) + (tail[None, :] + 1),
            (head[:, None] < N) & valid[None, :],
            other=0.0,
        )
        value = tl.min(old + tl.trans(arc), 1)
    tl.store(F + role_f + bits * N + tail, value, valid)


@triton.jit
def _backtrack(D, F, P, N: tl.constexpr, K: tl.constexpr):
    role = tl.program_id(0)
    end = tl.program_id(1)
    head = tl.arange(0, K)
    cost_index = role * (1 << N) * N
    distance = D + role * (N + 1) * (N + 1)
    route = P + (role * N + end) * N
    final = end
    bits = (1 << N) - 1
    for step in range(N - 1):
        tl.store(route + N - 1 - step, final + 1)
        prev = bits ^ (1 << final)
        valid = (head < N) & (((prev >> head) & 1) > 0)
        past = tl.load(F + cost_index + prev * N + head, valid, other=float("inf"))
        move = tl.load(distance + (head + 1) * (N + 1) + final + 1, valid, other=0.0)
        _, final = tl.reduce((past + move, head), 0, _pick)
        bits = prev
    tl.store(route, final + 1)


@lru_cache(maxsize=4)
def subsets_by_count(n, device):
    subsets = np.arange(1 << n, dtype=np.int32)
    counts = np.zeros(len(subsets), dtype=np.uint8)
    popcount = np.array([k.bit_count() for k in range(256)], dtype=np.int8)
    for bit in range(0, n, 8):
        counts += popcount[(subsets >> bit) & 255].astype(np.uint8)
    return tuple(
        torch.from_numpy(subsets[counts == size].copy()).to(device) for size in range(1, n + 1)
    )


def solve_role_paths(physical, role_chunk=ROLE_CHUNK):
    """Return all exact depot-to-terminal role paths, excluding the starting depot."""
    count, width, _ = physical.shape
    n = width - 1
    assert 1 <= n <= 20 and physical.dtype == torch.float64 and physical.is_cuda
    buckets = subsets_by_count(n, physical.device)
    values, paths = [], []
    rows = 32
    preds = triton.next_power_of_2(n)
    for distance in physical.split(role_chunk):
        batch = len(distance)
        encoded = distance.new_empty((batch, 1 << n, n))
        for i, masks in enumerate(buckets):
            _layer[(triton.cdiv(len(masks) * n, rows), batch)](
                distance,
                encoded,
                masks,
                len(masks),
                n,
                rows,
                preds,
                i == 0,
                num_warps=4,
                enable_fp_fusion=False,
            )
        path = torch.empty((batch, n, n), device=physical.device, dtype=torch.long)
        _backtrack[(batch, n)](
            distance, encoded, path, n, preds, num_warps=1, enable_fp_fusion=False
        )
        paths.append(path)
        values.append(encoded[:, -1].clone())
        del encoded
    scores = torch.cat(values, 0)
    return Anchors(scores, torch.cat(paths, 0), torch.zeros_like(scores, dtype=torch.long))


def finish_exact(distance, physical, role_chunk=ROLE_CHUNK):
    return close(distance, solve_role_paths(physical, role_chunk))
