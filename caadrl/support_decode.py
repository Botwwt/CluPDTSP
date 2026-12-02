"""Cover finite preterminal support and finish sampled insertions by exact length."""

from functools import lru_cache
from math import factorial

import torch

from .fit_pair_gap import draw, exclusive_right, gap_basis, gap_scores, gumbel, put_pair
from .successor_value import distmat


UPPER_BUDGET = 12800


def terminal_insert(route, pickup, delivery, distance):
    rows = torch.arange(len(route), device=route.device)[:, None, None]
    u, v = route[..., :-1], route[..., 1:]
    p, d = pickup[..., None], delivery[..., None]
    edges = torch.stack(
        (
            distance[rows, u, v],
            distance[rows, u, p],
            distance[rows, p, v],
            distance[rows, u, d],
            distance[rows, d, v],
            distance[rows, p, d].expand_as(u),
        ),
        -1,
    )
    s_p, s_d, s_both = gap_scores(edges, 0.0, 0.0)
    gp = torch.maximum(s_p + exclusive_right(s_d, maximum=True), s_both).argmax(-1)
    g = torch.arange(u.shape[-1], device=route.device)
    conditional = (s_p.gather(-1, gp[..., None]) + s_d).masked_fill(g < gp[..., None], -torch.inf)
    gd = torch.where(g == gp[..., None], s_both, conditional).argmax(-1)
    return put_pair(route, gp, gd, pickup, delivery)


def real_distance(xy):
    values = xy.to(torch.float64)
    return torch.linalg.vector_norm(values[:, None, :, :] - values[:, :, None, :], dim=-1)


def support_size(requests):
    count = requests * factorial(2 * (requests - 1)) // (2 ** (requests - 1))
    return count


@lru_cache(maxsize=4)
def partial_support(requests, device):
    """One precedence-feasible partial route for each relative visit order."""
    assert support_size(requests) <= UPPER_BUDGET
    groups = []
    for last in range(requests):
        all_mask = ((1 << requests) - 1) ^ (1 << last)
        routes = []

        def expand(picked, delivered, partial):
            if delivered == all_mask:
                routes.append((0, *partial, 0))
                return
            for r in range(requests):
                mask = 1 << r
                if not mask & all_mask or mask & delivered:
                    continue
                install = r + 1
                if picked & mask:
                    expand(picked, delivered | mask, partial + (install + requests,))
                else:
                    expand(picked | mask, delivered, partial + (install,))

        expand(0, 0, ())
        groups.append(routes)
    result = torch.as_tensor(groups, device=device, dtype=torch.long)
    assert result.shape == (requests, support_size(requests) // requests, 2 * requests)
    return result


def cover(model, actor, xy, samples, rng, temperature, *, priority_temperature, learned_scale):
    batch, nodes = xy.shape[:2]
    m = (nodes - 1) // 2
    device = xy.device
    patterns = partial_support(m, str(device))
    b = torch.arange(batch, device=device)
    ids = torch.arange(nodes, device=device)
    approx = distmat(xy)
    cache = model.prepare(actor.encode_nodes(xy)[0], xy, approx)
    learned = model.arc_cost(cache, ids[None, :, None].expand(batch, -1, -1), ids[None, None, :])
    arc = approx.lerp(learned, learned_scale)
    cost = arc[b[:, None, None, None], patterns[None, ..., :-1], patterns[None, ..., 1:]].sum(-1)
    # Order partial paths using the learned arc potential before inserting the final request.
    # Interleave the remaining requests across each percentile of the ordered lists.
    ordering = cost.argsort(dim=-1, stable=True).transpose(1, 2).contiguous().reshape(batch, -1)
    count = min(samples, ordering.shape[-1])
    batch_left = torch.arange(count, device=device) % m
    partial = patterns[batch_left[None, :], ordering[:, :count]]
    pickup = (batch_left + 1)[None, :].expand(batch, -1)
    complete = terminal_insert(partial, pickup, pickup + m, real_distance(xy))
    if samples == count:
        greedy = draw(
            actor,
            model,
            xy,
            0,
            rng,
            temperature,
            priority_temperature=priority_temperature,
            learned_scale=learned_scale,
        )
        return torch.cat((greedy, complete), dim=1)
    spare = samples - count
    gap = temperature[:, : spare + 1] if torch.is_tensor(temperature) else temperature
    order = (
        priority_temperature[:, : spare + 1]
        if torch.is_tensor(priority_temperature)
        else priority_temperature
    )
    extra = sampled_terminal(
        actor, model, xy, spare, rng, gap, priority_temperature=order, learned_scale=learned_scale
    )
    return torch.cat((extra[:, :1], complete, extra[:, 1:]), dim=1)


@torch.inference_mode()
def support_draw(
    actor, model, xy, samples, generator, temperature, *, priority_temperature, learned_scale
):
    if not samples:
        return draw(
            actor,
            model,
            xy,
            0,
            generator,
            temperature,
            priority_temperature=priority_temperature,
            learned_scale=learned_scale,
        )
    m = (xy.shape[1] - 1) // 2
    if support_size(m) <= UPPER_BUDGET:
        return cover(
            model,
            actor,
            xy,
            samples,
            generator,
            temperature,
            priority_temperature=priority_temperature,
            learned_scale=learned_scale,
        )
    return sampled_terminal(
        actor,
        model,
        xy,
        samples,
        generator,
        temperature,
        priority_temperature=priority_temperature,
        learned_scale=learned_scale,
    )


@torch.inference_mode()
def sampled_terminal(
    actor,
    model,
    xy,
    samples,
    generator,
    temperature,
    *,
    priority_temperature=0.65,
    learned_scale=1.0,
):
    if not 0 <= learned_scale <= 1:
        raise ValueError("learned_scale must be in [0, 1]")
    batch, nodes = xy.shape[:2]
    pairs = (nodes - 1) // 2
    rows = torch.arange(batch, device=xy.device)
    ids = torch.arange(nodes, device=xy.device)
    distance = distmat(xy)
    cache = model.prepare(actor.encode_nodes(xy)[0], xy, distance)
    if learned_scale:
        arc = model.arc_cost(cache, ids[None, :, None].expand(batch, -1, -1), ids[None, None, :])
        arc = distance.lerp(arc, learned_scale)
    else:
        arc = distance
    active = torch.zeros((batch, samples + 1, pairs), device=xy.device, dtype=torch.bool)
    route = torch.zeros((batch, samples + 1, 2), device=xy.device, dtype=torch.long)
    a = rows[:, None, None]
    for t in range(pairs):
        prior = model.priority_logits(cache, active)
        if samples:
            pair = (
                prior + priority_temperature * gumbel(prior.shape, xy.device, generator)
            ).argmax(-1)
            pair[:, 0] = prior[:, 0].argmax(-1)
        else:
            pair = prior.argmax(-1)
        pickup, delivery = pair + 1, pair + 1 + pairs
        if t:
            left, right = route[..., :-1], route[..., 1:]
            pu, de = pickup[..., None], delivery[..., None]
            edges = torch.stack(
                (
                    arc[a, left, right],
                    arc[a, left, pu],
                    arc[a, pu, right],
                    arc[a, left, de],
                    arc[a, de, right],
                    arc[a, pu, de].expand_as(left),
                ),
                -1,
            )
            grid = torch.arange(left.shape[-1], device=xy.device)
            basis = gap_basis(grid, max(1, left.shape[-1] - 1))
            p_bias = model.positional(cache, pickup, basis) * learned_scale
            d_bias = model.positional(cache, delivery, basis) * learned_scale
            p, d, same = gap_scores(edges, p_bias, d_bias)
            best = torch.maximum(p[:, :1] + exclusive_right(d[:, :1], maximum=True), same[:, :1])
            if samples:
                marginal = torch.logaddexp(
                    p / temperature + exclusive_right(d / temperature), same / temperature
                )
                gp = (marginal + gumbel(p.shape, xy.device, generator)).argmax(-1)
                gp[:, 0] = best[:, 0].argmax(-1)
            else:
                gp = best.argmax(-1)
            conditional = (p.gather(-1, gp[..., None]) + d).masked_fill(
                grid < gp[..., None], -torch.inf
            )
            conditional = torch.where(grid == gp[..., None], same, conditional)
            if samples:
                gd = (conditional + temperature * gumbel(d.shape, xy.device, generator)).argmax(-1)
                gd[:, 0] = conditional[:, 0].argmax(-1)
            else:
                gd = conditional.argmax(-1)
        else:
            gp = gd = torch.zeros_like(pair)
        if samples and t == pairs - 1:
            greedy = put_pair(route[:, :1], gp[:, :1], gd[:, :1], pickup[:, :1], delivery[:, :1])
            sample = terminal_insert(
                route[:, 1:], pickup[:, 1:], delivery[:, 1:], real_distance(xy)
            )
            route = torch.cat((greedy, sample), dim=1)
        else:
            route = put_pair(route, gp, gd, pickup, delivery)
        active.scatter_(-1, pair[..., None], True)
    assert active.all()
    return route
