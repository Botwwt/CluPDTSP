"""Find the least-cost route through the union of compatible open-path prefixes."""

from typing import NamedTuple

import torch


class ReducedPaths(NamedTuple):
    routes: torch.Tensor
    values: torch.Tensor
    states: torch.Tensor
    original: torch.Tensor


def _state_groups(paths):
    """Group by identical visited set and tail; verify the fast key against exact bits."""
    count, _, width = paths.shape
    n = width - 1
    node = paths[:, :, 1:] - 1
    device = paths.device
    generator = torch.Generator(device=device).manual_seed(146668)
    weights = torch.randint(0, 2**62, (2, n), dtype=torch.int64, device=device, generator=generator)
    key = weights[0, node].cumsum(-1) + weights[1, node]
    ordered, indices = key.transpose(1, 2).sort(dim=-1, stable=True)
    tail = node.transpose(1, 2).gather(-1, indices)
    word = torch.arange((n + 59) // 60, device=device)
    bit = torch.bitwise_left_shift(1, node.remainder(60))
    exact = (((node[..., None] // 60) == word) * bit[..., None]).cumsum(2).transpose(1, 2)
    exact = exact.gather(2, indices[..., None].expand_as(exact))
    equal_hash = ordered[..., 1:] == ordered[..., :-1]
    equal_state = (tail[..., 1:] == tail[..., :-1]) & (exact[:, :, 1:] == exact[:, :, :-1]).all(-1)
    assert torch.equal(equal_hash & equal_state, equal_hash), "Prefix key collision"
    ordinal = torch.cat((torch.zeros_like(ordered[..., :1]), (~equal_hash).long()), dim=-1).cumsum(
        -1
    )
    groups = torch.zeros_like(indices).scatter(2, indices, ordinal)
    return groups, ordinal[..., -1] + 1


def reduce_prefixes(physical, paths):
    """Compute prefix dominance and trace back direct role paths before the handoff."""
    count, draws, width = paths.shape
    assert physical.shape == (count, width, width)
    assert paths.dtype == torch.long and draws > 0 and width > 1
    dev = physical.device
    groups, number = _state_groups(paths)
    rows = torch.arange(count, device=dev)[:, None, None]
    edge = physical[rows, paths[:, :, :-1], paths[:, :, 1:]].transpose(1, 2).contiguous()
    before = edge.sum(1)
    lane = torch.arange(draws, device=dev)[None, :].expand(count, draws)
    current = physical.new_zeros((count, draws))
    trace = []
    for i in range(width - 1):
        group = groups[:, i]
        step = current + edge[:, i]
        best = torch.full_like(step, torch.inf).scatter_reduce_(
            1, group, step, reduce="amin", include_self=True
        )
        current = best.gather(1, group)
        candidate = torch.where(step == current, lane, draws)
        donor = torch.full_like(group, draws).scatter_reduce_(
            1, group, candidate, reduce="amin", include_self=True
        )
        trace.append(donor.gather(1, group))
    past = lane
    output = [paths[:, :, 0]]
    for i in range(width - 2, -1, -1):
        past = trace[i].gather(1, past)
        output.append(paths[:, :, i + 1].gather(1, past))
    out = torch.stack((output[0], *output[:0:-1]), -1)
    return ReducedPaths(out, current, number.sum(-1), before)
