"""Check frontier updates, gradients and variable-size decoding before training."""

import argparse
import json

import numpy as np
import torch

from benchmark import MODEL_VARIANTS, sample
from instances import valid_length
from model import MultiClusterCAADRL, coordinate_affinity
from policy_rollout import rollout


@torch.no_grad()
def check_frontier(model, coords):
    problem = model.encode(coords)
    _, tours, _ = rollout(model, coords, problem, 3)
    frontier = model.initial_frontier(problem, tours.size(1))
    nodes = torch.arange(coords.size(1), device=coords.device)
    visited = torch.zeros_like(frontier[..., 0], dtype=torch.bool)
    visited[..., 0] = True
    pickup_role = (nodes > 0) & (nodes <= problem.pairs)
    delivery_role = nodes > problem.pairs
    maximum = 0.0
    for action in tours[..., 1:-1].unbind(dim=-1):
        pending = ~visited
        unlocked = visited[..., problem.partner]
        masks = torch.stack((pending & pickup_role, pending & delivery_role & unlocked,
                             pending & delivery_role & ~unlocked), dim=-1)
        recomputed = torch.einsum("bkn,brkc->brnc", problem.affinity_columns, masks.to(coords.dtype))
        maximum = max(maximum, float((frontier - recomputed).abs().max()))
        torch.testing.assert_close(frontier, recomputed, atol=2e-6, rtol=2e-6)
        frontier = model.advance_frontier(problem, frontier, action)
        visited.scatter_(-1, action[..., None], True)
    for xy, paths in zip(coords.cpu().numpy(), tours.cpu().numpy(), strict=True):
        for path in paths:
            valid_length(xy, path)
    return maximum


@torch.no_grad()
def check_coordinates(xy):
    model = MultiClusterCAADRL().to(xy.device).eval()
    _, routes, _ = rollout(model, xy, model.encode(xy), 1, greedy=True)
    size = xy.size(1) - 1
    pair_order = torch.arange(size // 2, 0, -1, device=xy.device)
    order = torch.cat((pair_order.new_zeros(1), pair_order, pair_order + size // 2))
    permuted = xy[:, order]
    _, reordered, _ = rollout(model, permuted, model.encode(permuted), 1, greedy=True)
    torch.testing.assert_close(routes, order[reordered])
    copied = 2.7 * xy + xy.new_tensor([1.4, -0.9])
    _, transformed, _ = rollout(model, copied, model.encode(copied), 1, greedy=True)
    torch.testing.assert_close(routes, transformed)
    return dict(paired_label_permutation=True, translation_and_isotropic_scale=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(234)
    device = torch.device(args.device)
    result = {}
    for group in ("eight-020", "eight-050", "uniform-080", "eight-120", "transfer-8-500"):
        array, truth = sample(group, "validation", 2)
        xy = torch.from_numpy(array).to(device)
        model = MultiClusterCAADRL().to(device).eval()
        entry = dict(max_frontier_error=check_frontier(model, xy))
        if group.startswith("eight") or group.startswith("transfer-8-"):
            weights = coordinate_affinity(xy[:, 1:])[0].cpu().numpy()
            same = truth[..., :, None] == truth[..., None, :]
            entry["within_true_cluster_mass"] = float((weights * same).sum(axis=-1).mean())
            entry["uniform_neighbor_mass"] = float(((same.sum(axis=-1) - 1) / (xy.size(1) - 2)).mean())
            if entry["within_true_cluster_mass"] <= entry["uniform_neighbor_mass"]:
                raise ValueError("Spatial affinity failed the cluster recovery diagnostic")
        result[group] = entry
    array, _ = sample("eight-020", "validation", 3)
    xy = torch.from_numpy(array).to(device)
    result["coordinate_checks"] = check_coordinates(xy)
    for variant in MODEL_VARIANTS:
        model = MultiClusterCAADRL(variant).to(device)
        costs, tours, logp = rollout(model, xy, model.encode(xy), 4, training=True,
                                     starts=torch.tensor([1, 2, 3], device=device))
        ((costs - costs.mean(dim=1, keepdim=True)).detach() * logp).mean().backward()
        if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in model.parameters()):
            raise ValueError(f"Disconnected or nonfinite gradient: {variant}")
        result[variant] = dict(parameters=sum(p.numel() for p in model.parameters()))
    weights = coordinate_affinity(torch.zeros((2, 20, 2), device=device))[0]
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones_like(weights[..., 0]))
    assert np.isfinite(weights.cpu().numpy()).all()
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
