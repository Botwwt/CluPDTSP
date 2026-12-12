"""Common pickup-before-delivery construction and sampling for all three policies."""

import torch

from construction import route_lengths, sample_actions


def rollout(policy, coords, encoded, width, *, greedy=False, starts=None, training=False):
    batch, nodes, _ = coords.shape
    pairs = (nodes - 1) // 2
    device = coords.device
    depot = torch.zeros((batch, width), dtype=torch.long, device=device)
    last = first = depot
    visited = torch.zeros((batch, width, nodes), dtype=torch.bool, device=device)
    visited[..., 0] = True
    path = [depot]
    likelihood = coords.new_zeros((batch, width)) if training else None
    incremental = getattr(policy, "initial_frontier", None)
    frontier = incremental(encoded, width) if incremental else None
    for step in range(nodes - 1):
        excluded = torch.cat((visited[..., :pairs + 1],
                              visited[..., pairs + 1:] | ~visited[..., 1:pairs + 1]), dim=-1)
        forced = step == 0 and starts is not None
        used = slice(0, 1) if forced else slice(None)
        indices = first[:, used], last[:, used], excluded[:, used]
        if incremental:
            state = frontier[:, used] if frontier is not None else None
            probabilities = policy.probabilities(encoded, *indices, state)
        else:
            probabilities = policy.probabilities(encoded, *indices)
        with torch.no_grad():
            chosen = probabilities.argmax(dim=-1) if greedy else sample_actions(probabilities)
        if training:
            selected = probabilities.gather(-1, chosen[..., None]).squeeze(-1)
            logp = selected.clamp_min(torch.finfo(selected.dtype).tiny).log()
            likelihood = likelihood + (torch.nn.functional.pad(logp, (0, width - 1)) if forced else logp)
        if forced:
            chosen = torch.cat((chosen, starts.expand(batch, -1)), dim=-1)
        if step == 0:
            first = chosen
        visited = visited.scatter(-1, chosen[..., None], True)
        if incremental and frontier is not None and step + 1 < nodes - 1:
            frontier = policy.advance_frontier(encoded, frontier, chosen)
        path.append(chosen)
        last = chosen
    path.append(depot)
    routes = torch.stack(path, dim=-1)
    return route_lengths(coords, routes), routes, likelihood
