"""Build role-conditioned samples inside the same complete-route budget."""

import torch

from .fit_pair_gap import exclusive_right, gap_basis, gap_scores, gumbel, put_pair
from .role_exact_state import eligible, members
from .successor_value import distmat
from .support_decode import support_draw, support_size, terminal_insert, real_distance, UPPER_BUDGET

MAX_DENSE_REQUESTS = 20


@torch.inference_mode()
def role_draw(
    actor,
    model,
    xy,
    samples,
    generator,
    temperature,
    *,
    priority_temperature,
    learned_scale,
    threshold,
):
    count = (xy.shape[1] - 1) // 2
    if not samples or support_size(count) <= UPPER_BUDGET or count > MAX_DENSE_REQUESTS:
        return support_draw(
            actor,
            model,
            xy,
            samples,
            generator,
            temperature,
            priority_temperature=priority_temperature,
            learned_scale=learned_scale,
        )
    if samples < 2:
        raise ValueError("The common role sampler requires at least two sample lanes.")
    return conditional_samples(
        actor,
        model,
        xy,
        samples,
        generator,
        temperature,
        priority_temperature=priority_temperature,
        learned_scale=learned_scale,
        threshold=threshold,
    )


@torch.inference_mode()
def conditional_samples(
    actor,
    model,
    xy,
    samples,
    generator,
    temperature,
    *,
    priority_temperature=0.65,
    learned_scale=1.0,
    threshold=0.88,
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
    mask = eligible(xy, threshold) if 1 <= pairs <= MAX_DENSE_REQUESTS else None
    use_role = mask is not None and bool(mask.any())
    physical = real_distance(xy)
    if use_role:
        from .role_subset_cuda import finish_exact

        local = physical[mask]
        _, role_route = finish_exact(local, members(local))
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
            if use_role:
                # The reserved role lane is constructed directly. Lane 1 of the
                # pair sampler never becomes a complete route for those cases.
                first = greedy.clone()
                first[mask, 0] = role_route
                first[~mask] = (
                    terminal_insert(
                        route[~mask, 1:2], pickup[~mask, 1:2], delivery[~mask, 1:2], physical[~mask]
                    )
                    if bool((~mask).any())
                    else first[~mask]
                )
                rest = terminal_insert(route[:, 2:], pickup[:, 2:], delivery[:, 2:], physical)
                sample = torch.cat((first, rest), dim=1)
            else:
                sample = terminal_insert(route[:, 1:], pickup[:, 1:], delivery[:, 1:], physical)
            route = torch.cat((greedy, sample), dim=1)
        else:
            route = put_pair(route, gp, gd, pickup, delivery)
        active.scatter_(-1, pair[..., None], True)
    assert active.all()
    return route
