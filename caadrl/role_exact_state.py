"""Role-path tensors for completion of one sample inside the shared head."""

from typing import NamedTuple
import torch


class Anchors(NamedTuple):
    cost: torch.Tensor
    path: torch.Tensor
    draw: torch.Tensor


def members(distance):
    n = (distance.shape[-1] - 1) // 2
    index = torch.arange(n + 1, device=distance.device)
    ids = torch.stack((index, torch.where(index > 0, index + n, index)))
    return (
        distance[
            torch.arange(len(distance), device=distance.device)[:, None, None, None],
            ids[None, :, :, None],
            ids[None, :, None, :],
        ]
        .flatten(0, 1)
        .contiguous()
    )


def close(distance, choices):
    b, n = len(distance), choices.path.shape[-1]
    cost = choices.cost.view(b, 2, n)
    paths = choices.path.view(b, 2, n, n)
    all_cost = cost[:, 0, :, None] + distance[:, 1 : n + 1, n + 1 :] + cost[:, 1, None, :]
    values, idx = all_cost.flatten(1).min(-1)
    row = torch.arange(b, device=distance.device)
    first = paths[row, 0, idx // n]
    last = paths[row, 1, idx % n].flip(-1) + n
    zero = first.new_zeros((b, 1))
    return values, torch.cat((zero, first, last, zero), dim=-1)


def eligible(points, threshold):
    count, nodes, _ = points.shape
    n = (nodes - 1) // 2
    roles = points[:, 1:].reshape(count, 2, n, 2)
    center = roles.mean(2)
    spread = (roles - center[:, :, None]).square().sum(-1).mean(-1).sqrt().sum(-1).clamp_min(1e-12)
    return torch.linalg.vector_norm(center[:, 0] - center[:, 1], dim=-1) / spread >= threshold
