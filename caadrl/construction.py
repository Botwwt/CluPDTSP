"""CAADRL reconstruction and common precedence-constrained rollout engine."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn


VARIANTS = (
    "full",
    "gated",
    "global-only",
    "role-only",
    "single-decoder",
    "single-rollout",
    "pair-geometry",
    "two-ended",
    "edge-context",
    "joint-anchors",
    "insertion",
    "contextual-insertion",
    "paired-insertion",
    "regret-insertion",
)


def gather_nodes(values, nodes):
    return values.gather(1, nodes[..., None].expand(-1, -1, values.size(-1)))


class EncoderLayer(nn.Module):
    def __init__(self, width, heads, variant):
        super().__init__()
        self.global_attention = (
            None
            if variant == "role-only"
            else nn.MultiheadAttention(width, heads, batch_first=True)
        )
        self.role_attention = (
            None
            if variant == "global-only"
            else nn.MultiheadAttention(width, heads, batch_first=True)
        )
        self.fuse = nn.Linear(width, width, bias=False)
        self.attention_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, 4 * width), nn.ReLU(), nn.Linear(4 * width, width)
        )
        self.output_norm = nn.LayerNorm(width)

    def forward(self, h, excluded_roles):
        update = 0
        if self.global_attention is not None:
            update = self.global_attention(h, h, h, need_weights=False)[0]
        if self.role_attention is not None:
            update = (
                update
                + self.role_attention(h, h, h, attn_mask=excluded_roles, need_weights=False)[0]
            )
        h = self.attention_norm(h + self.fuse(update))
        return self.output_norm(h + self.feed_forward(h))


@dataclass
class Encoded:
    keys_t: torch.Tensor
    values: torch.Tensor
    path_first: torch.Tensor
    path_last: torch.Tensor
    role_last: torch.Tensor | None
    role_pool: torch.Tensor | None
    distance: torch.Tensor | None = None
    opposite_path: torch.Tensor | None = None
    transition_bias: torch.Tensor | None = None
    neighbor_affinity: torch.Tensor | None = None
    anchor_probabilities: torch.Tensor | None = None
    insertion_edges: torch.Tensor | None = None
    insertion_scale: torch.Tensor | None = None
    insertion_moments: torch.Tensor | None = None
    gap_queries: torch.Tensor | None = None
    insertion_priorities: torch.Tensor | None = None


class CAADRL(nn.Module):
    def __init__(self, variant="full", width=128, layers=6, heads=8):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown CAADRL variant: {variant}")
        self.regret_insertion = variant == "regret-insertion"
        self.contextual_insertion = variant in (
            "contextual-insertion",
            "paired-insertion",
            "regret-insertion",
        )
        self.paired_insertion = variant == "paired-insertion"
        self.insertion = variant == "insertion" or self.contextual_insertion
        self.joint_anchors = variant == "joint-anchors"
        self.edge_context = variant in ("edge-context", "joint-anchors")
        self.two_ended = variant == "two-ended" or self.edge_context
        self.pair_geometry = variant == "pair-geometry" or self.two_ended or self.insertion
        self.embedding = nn.Linear(6 if self.pair_geometry else 3, width)
        self.depot = nn.MultiheadAttention(width, heads, batch_first=True)
        self.encoder = nn.ModuleList(EncoderLayer(width, heads, variant) for _ in range(layers))
        self.first_path = nn.Linear(width, width, bias=False)
        self.last_path = nn.Linear(width, width, bias=False)
        self.keys = nn.Linear(width, width, bias=False)
        self.values = nn.Linear(width, width, bias=False)
        self.last_role = self.pool_role = None
        if variant != "single-decoder":
            self.last_role = nn.Linear(width, width, bias=False)
            self.pool_role = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(2 * width, 1) if variant == "gated" else None
        self.opposite_path = (
            nn.Linear(width, width, bias=False) if self.two_ended or self.paired_insertion else None
        )
        if self.two_ended:
            self.frontier_context = nn.Parameter(torch.zeros(2, width))
            self.frontier_score = nn.Linear(width, 1, bias=False)
        if self.edge_context or self.insertion:
            self.transition_from = nn.Linear(width, 16, bias=False)
            self.transition_to = nn.Linear(width, 16, bias=False)
            self.transition_geometry = nn.Linear(4, 16, bias=False)
            self.transition_value = nn.Linear(16, 1, bias=False)
        if self.contextual_insertion:
            self.gap_query = nn.Linear(width, 8, bias=False)
            self.gap_neighborhood_query = nn.Linear(4, 8, bias=False)
        if self.regret_insertion:
            self.insertion_priority = nn.Linear(width, 3, bias=False)
            nn.init.zeros_(self.insertion_priority.weight)
        if self.edge_context:
            self.neighbor_score = nn.Linear(width, 1, bias=False)
        if self.joint_anchors:
            self.anchor_pickups = nn.Linear(width, 16, bias=False)
            self.anchor_deliveries = nn.Linear(width, 16, bias=False)
        self.scale = width**-0.5

    def encode_nodes(self, coords):
        count = (coords.size(1) - 1) // 2
        ids = torch.arange(coords.size(1), device=coords.device)
        roles = (ids > 0).long() + (ids > count).long()
        roles_as_features = roles.to(coords.dtype)[None, :, None].expand(coords.size(0), -1, -1)
        features = (coords, roles_as_features)
        distance = None
        if self.pair_geometry:
            partners = torch.cat((ids[:1], ids[count + 1 :], ids[1 : count + 1]))
            displacement = coords[:, partners] - coords
            pair_length = torch.linalg.vector_norm(displacement, dim=-1, keepdim=True)
            features += displacement, pair_length
            distance = torch.cdist(coords, coords)
        h = self.embedding(torch.cat(features, dim=-1))
        depot = self.depot(h[:, :1], h[:, 1:], h[:, 1:], need_weights=False)[0]
        h = torch.cat((depot, h[:, 1:]), dim=1)
        excluded = roles[:, None] != roles[None, :]
        for layer in self.encoder:
            h = layer(h, excluded)
        return h, ids, excluded, distance

    def encode(self, coords, *, encoded_nodes=None):
        h, ids, excluded, distance = (
            self.encode_nodes(coords) if encoded_nodes is None else encoded_nodes
        )
        count = (coords.size(1) - 1) // 2
        role_last = role_pool = None
        if self.last_role is not None:
            pooled = torch.stack(
                (h[:, 0], h[:, 1 : count + 1].mean(dim=1), h[:, count + 1 :].mean(dim=1)), dim=1
            )
            role_last = self.last_role(h)
            role_pool = self.pool_role(pooled)
        opposite = None if self.opposite_path is None else self.opposite_path(h)
        transition = affinity = anchors = insertion_edges = insertion_scale = None
        insertion_moments = gap_queries = insertion_priorities = None
        if self.edge_context or self.insertion:
            displacement = coords[:, None] - coords[:, :, None]
            same_role = (
                (~excluded)[None, :, :, None].expand(coords.size(0), -1, -1, -1).to(coords.dtype)
            )
            geometry = torch.cat((displacement, distance[..., None], same_role), dim=-1)
            message = (
                self.transition_from(h)[:, :, None]
                + self.transition_to(h)[:, None]
                + self.transition_geometry(geometry)
            )
            transition = self.transition_value(message.tanh()).squeeze(-1)
        if self.edge_context:
            identity = ids[:, None] == ids[None, :]
            affinity = (-10 * distance).exp().masked_fill(identity, 0.0)
        if self.insertion:
            customers = ids[1:]
            diagonal = customers[:, None] == customers[None, :]
            nearest = distance[:, 1:, 1:].masked_fill(diagonal, torch.inf).amin(dim=-1)
            insertion_scale = nearest.mean(dim=-1).clamp_min(1e-3).reciprocal()
            gap_scale = 2 * insertion_scale if self.regret_insertion else insertion_scale
            insertion_edges = transition - gap_scale[:, None, None] * distance
        if self.contextual_insertion:
            scaled_distance = insertion_scale[:, None, None] * distance
            scaled_displacement = insertion_scale[:, None, None, None] * displacement
            context_neighbors = (
                (~excluded | (ids[:, None] == 0))
                & (ids[None, :] > 0)
                & (ids[:, None] != ids[None, :])
            )
            weights = (-0.5 * scaled_distance).exp().masked_fill(~context_neighbors, 0.0)
            weights = weights / (1.0 + weights.sum(dim=-1, keepdim=True))
            neighbor_features = torch.cat(
                (
                    torch.ones_like(distance)[..., None],
                    scaled_displacement,
                    scaled_distance[..., None],
                ),
                dim=-1,
            )
            # Keep each source customer's contributions contiguous for rollout updates.
            insertion_moments = (
                (weights[..., None] * neighbor_features).transpose(1, 2).contiguous()
            )
            gap_queries = self.gap_query(h)
        if self.regret_insertion:
            insertion_priorities = h.new_tensor((2.0, 3.0, 1.5)) + self.insertion_priority(h).tanh()
        if self.joint_anchors:
            pickups, deliveries = slice(1, count + 1), slice(count + 1, None)
            start = self.anchor_pickups(h[:, pickups])
            finish = self.anchor_deliveries(h[:, deliveries])
            joint = 0.25 * start.bmm(finish.transpose(1, 2))
            depot_bias = transition[:, 0, pickups, None] + transition[:, None, deliveries, 0]
            depot_distance = distance[:, 0, pickups, None] + distance[:, None, deliveries, 0]
            distance_weight = 24 * sqrt((2 * count) / 80)
            anchors = (joint + depot_bias - distance_weight * depot_distance).flatten(1).softmax(-1)
        return Encoded(
            self.keys(h).transpose(1, 2).contiguous(),
            self.values(h),
            self.first_path(h),
            self.last_path(h),
            role_last,
            role_pool,
            distance,
            opposite,
            transition,
            affinity,
            anchors,
            insertion_edges,
            insertion_scale,
            insertion_moments,
            gap_queries,
            insertion_priorities,
        )

    def insertion_context_bias(self, cache, remaining, chosen, before, after):
        dimensions = remaining.size(-1)
        selected = remaining.gather(
            2, chosen[..., None, None].expand(-1, -1, 1, dimensions)
        ).squeeze(2)
        queries = (
            gather_nodes(cache.gap_queries, chosen) + self.gap_neighborhood_query(selected)
        ).tanh()
        left_query, right_query = queries.chunk(2, dim=-1)
        left = remaining.gather(2, before[..., None].expand(-1, -1, -1, dimensions))
        right = remaining.gather(2, after[..., None].expand(-1, -1, -1, dimensions))
        return (left * left_query[..., None, :] + right * right_query[..., None, :]).sum(dim=-1)

    def _branch(self, query, cache, excluded):
        scores = (query.bmm(cache.keys_t) * self.scale).masked_fill(excluded, -torch.inf)
        glimpse = scores.softmax(dim=-1).bmm(cache.values)
        logits = 10.0 * (glimpse.bmm(cache.keys_t) * self.scale).tanh()
        return logits.masked_fill(excluded, -torch.inf).softmax(dim=-1)

    def _mixture(self, cache, first, last, excluded, context=None):
        q_path = gather_nodes(cache.path_first, first) + gather_nodes(cache.path_last, last)
        if context is not None:
            q_path = q_path + context
        p_path = self._branch(q_path, cache, excluded)
        if cache.role_last is None:
            return p_path
        count = (excluded.size(-1) - 1) // 2
        role = (last > 0).long() + (last > count).long()
        q_role = gather_nodes(cache.role_last, last) + gather_nodes(cache.role_pool, role)
        p_role = self._branch(q_role, cache, excluded)
        weight = 0.5 if self.gate is None else self.gate(torch.cat((q_path, q_role), -1)).sigmoid()
        return (weight * p_path + (1 - weight) * p_role).masked_fill(excluded, 0.0)

    def probabilities(self, cache, first, last, excluded):
        mixture = self._mixture(cache, first, last, excluded)
        if cache.role_last is None:
            return mixture
        if cache.distance is not None:
            edge_length = gather_nodes(cache.distance, last)
            distance_weight = 24 * sqrt((excluded.size(-1) - 1) / 80)
            scores = mixture.clamp_min(1e-30).log() / 0.85 - distance_weight * edge_length
            return scores.masked_fill(excluded, -torch.inf).softmax(dim=-1)
        return mixture / mixture.sum(dim=-1, keepdim=True)

    def frontier_probabilities(self, cache, first, last, excluded, progress):
        batch, doubled, nodes = excluded.shape
        candidates = doubled // 2
        other = last.reshape(batch, 2, candidates).flip(1).reshape(batch, doubled)
        direction = self.frontier_context[:, None].expand(2, candidates, -1).reshape(1, doubled, -1)
        context = gather_nodes(cache.opposite_path, other) + direction
        mixture = self._mixture(cache, first, last, excluded, context)
        own_distance = gather_nodes(cache.distance, last)
        opposite_distance = (
            own_distance.reshape(batch, 2, candidates, nodes).flip(1).reshape_as(own_distance)
        )
        distance_weight = 24 * sqrt((nodes - 1) / 80)
        edge_cost = own_distance + (0.25 + 0.75 * progress) * opposite_distance
        scores = (
            mixture.clamp_min(1e-30).log() / 0.85
            + self.frontier_score(context)
            - distance_weight * edge_cost
        )
        if cache.transition_bias is not None:
            neighbors = (~excluded).to(scores.dtype).bmm(cache.neighbor_affinity).log1p()
            state = context + gather_nodes(cache.path_last, last)
            scores = (
                scores
                + gather_nodes(cache.transition_bias, last)
                + self.neighbor_score(state).tanh() * neighbors
            )
        scores = scores.masked_fill(excluded, -torch.inf)
        return (
            scores.reshape(batch, 2, candidates, nodes).transpose(1, 2).flatten(-2).softmax(dim=-1)
        )


def sample_actions(probabilities, *, generator=None):
    # An exponential race gives categorical samples without a per-step host sync.
    noise = torch.empty_like(probabilities).exponential_(generator=generator)
    return (probabilities / noise).argmax(dim=-1)


def route_lengths(coords, routes):
    batch = torch.arange(coords.size(0), device=coords.device)[:, None, None]
    # Accumulate in double precision for stable incumbent selection and audit parity.
    route_coords = coords[batch, routes].double()
    return torch.linalg.vector_norm(route_coords.diff(dim=-2), dim=-1).sum(dim=-1)


def two_ended_rollout(
    policy, coords, cache, candidates, *, greedy, forced_starts, track_log_likelihood
):
    batch, nodes, _ = coords.shape
    pairs = (nodes - 1) // 2
    origin = torch.zeros((batch, candidates), dtype=torch.long, device=coords.device)
    first_left = first_right = left = right = left_count = right_count = origin
    placement = torch.zeros((batch, candidates, nodes), dtype=torch.int8, device=coords.device)
    placement[..., 0] = 1
    routes = torch.zeros((batch, candidates, nodes + 1), dtype=torch.long, device=coords.device)
    likelihood = coords.new_zeros((batch, candidates))
    filled = 0
    if cache.anchor_probabilities is not None:
        probabilities = cache.anchor_probabilities[:, None].expand(-1, candidates, -1)
        if greedy:
            anchor = probabilities.argmax(dim=-1)
        else:
            with torch.no_grad():
                anchor = sample_actions(probabilities)
        first_left = left = anchor // pairs + 1
        first_right = right = anchor % pairs + pairs + 1
        routes[..., 1], routes[..., -2] = left, right
        placement.scatter_(-1, left[..., None], 1)
        placement.scatter_(-1, right[..., None], -1)
        left_count = right_count = torch.ones_like(origin)
        if track_log_likelihood:
            selected = probabilities.gather(-1, anchor[..., None]).squeeze(-1)
            likelihood = selected.clamp_min(torch.finfo(selected.dtype).tiny).log()
        filled = 2
    for step in range(filled, nodes - 1):
        if step == 0 and forced_starts is not None:
            # Keep one forced start per request and expose starts from both sides during training.
            start_side = (
                torch.arange(batch, device=coords.device)[:, None]
                + torch.arange(candidates, device=coords.device)[None, :]
            ) % 2
            action = forced_starts[None, :] + start_side * (pairs + nodes)
        else:
            visited = placement != 0
            pickup_left = placement[..., 1 : pairs + 1] == 1
            delivery_right = placement[..., pairs + 1 :] == -1
            left_mask = torch.cat(
                (visited[..., : pairs + 1], visited[..., pairs + 1 :] | ~pickup_left), -1
            )
            right_mask = torch.cat(
                (
                    visited[..., :1],
                    visited[..., 1 : pairs + 1] | ~delivery_right,
                    visited[..., pairs + 1 :],
                ),
                -1,
            )
            probabilities = policy.frontier_probabilities(
                cache,
                torch.cat((first_left, first_right), 1),
                torch.cat((left, right), 1),
                torch.cat((left_mask, right_mask), 1),
                step / (nodes - 2),
            )
            if greedy:
                action = probabilities.argmax(dim=-1)
            else:
                with torch.no_grad():
                    action = sample_actions(probabilities)
            if track_log_likelihood:
                selected = probabilities.gather(-1, action[..., None]).squeeze(-1)
                likelihood = likelihood + selected.clamp_min(torch.finfo(selected.dtype).tiny).log()
        from_right = action >= nodes
        chosen = action % nodes
        slot = torch.where(from_right, nodes - 1 - right_count, 1 + left_count)
        routes.scatter_(-1, slot[..., None], chosen[..., None])
        side = (1 - 2 * from_right.to(torch.int8))[..., None]
        placement = placement.scatter(-1, chosen[..., None], side)
        first_left = torch.where(~from_right & (first_left == 0), chosen, first_left)
        first_right = torch.where(from_right & (first_right == 0), chosen, first_right)
        left = torch.where(from_right, left, chosen)
        right = torch.where(from_right, chosen, right)
        left_count = left_count + ~from_right
        right_count = right_count + from_right
    return route_lengths(coords, routes), routes, likelihood


def role_gap_mask(before, after, delivery, pairs):
    return torch.where(delivery, (after > 0) & (after <= pairs), before > pairs)


@torch.no_grad()
def insertion_opportunities(distance, before, after):
    """Find the minimum insertion cost and cost of giving up the best role-compatible gap."""
    batch = torch.arange(distance.size(0), device=distance.device)[:, None, None]
    nodes = distance.size(-1)
    pairs = (nodes - 1) // 2
    costs = (
        distance[batch, before] + distance[batch, after] - distance[batch, before, after][..., None]
    )
    if before.size(-1) == 1:
        best = costs.squeeze(-2).clamp_min(0)
        return best, torch.zeros_like(best)

    deliveries = torch.arange(nodes, device=distance.device) > pairs
    costs.masked_fill_(
        role_gap_mask(before[..., None], after[..., None], deliveries, pairs), torch.inf
    )
    best, second = costs.topk(2, dim=-2, largest=False).values.unbind(dim=-2)
    regret = torch.where(second.isfinite(), second - best, 0.0)
    return best.clamp_min(0), regret


def insertion_rollout(
    policy, coords, cache, candidates, *, greedy, forced_starts, track_log_likelihood
):
    batch_size, nodes, _ = coords.shape
    pairs = (nodes - 1) // 2
    batch = torch.arange(batch_size, device=coords.device)[:, None, None]
    route_positions = torch.arange(nodes + 1, device=coords.device)
    routes = torch.zeros(
        (batch_size, candidates, nodes + 1), dtype=torch.long, device=coords.device
    )
    visited = torch.zeros_like(routes[..., :-1], dtype=torch.bool)
    visited[..., 0] = True
    last = routes[..., 0]
    nearest = gather_nodes(cache.distance, last)
    edges = cache.insertion_edges
    contributions = cache.insertion_moments
    remaining = None if contributions is None else contributions.sum(dim=1)[:, None]
    likelihood = coords.new_zeros((batch_size, candidates))
    for step in range(nodes - 1):
        before, after = routes[..., : step + 1], routes[..., 1 : step + 2]
        if step == 0 and forced_starts is not None:
            chosen = forced_starts[None, :].expand(batch_size, -1)
        else:
            excluded = torch.cat(
                (
                    visited[..., : pairs + 1],
                    visited[..., pairs + 1 :] | ~visited[..., 1 : pairs + 1],
                ),
                dim=-1,
            )
            mixture = policy._mixture(cache, routes[..., 1], last, excluded)
            logits = mixture.clamp_min(1e-30).log() / 0.85
            if cache.insertion_priorities is None:
                logits = logits - 0.5 * cache.insertion_scale[:, None, None] * nearest
            else:
                best, regret = insertion_opportunities(cache.distance, before, after)
                features = torch.stack((best, regret, nearest), dim=-1)
                features = (cache.insertion_scale[:, None, None, None] * features).log1p()
                logits = logits + (features * cache.insertion_priorities[:, None]).sum(dim=-1)
            probabilities = logits.masked_fill(excluded, -torch.inf).softmax(dim=-1)
            with torch.no_grad():
                chosen = probabilities.argmax(dim=-1) if greedy else sample_actions(probabilities)
            if track_log_likelihood:
                chosen_probability = probabilities.gather(-1, chosen[..., None]).squeeze(-1)
                likelihood = likelihood + chosen_probability.clamp_min(1e-30).log()

        node = chosen[..., None]
        if cache.insertion_priorities is not None:
            gap_mask = role_gap_mask(before, after, node > pairs, pairs)
        else:
            pickup = (node - pairs).clamp_min(0)
            first_allowed = (before == pickup).to(torch.int32).argmax(dim=-1)
            gap_mask = route_positions[: step + 1] < first_allowed[..., None]
        gap_logits = (
            edges[batch, before, node] + edges[batch, node, after] - edges[batch, before, after]
        )
        if remaining is not None:
            remaining = remaining - contributions[batch.squeeze(-1), chosen]
            gap_logits = gap_logits + policy.insertion_context_bias(
                cache, remaining, chosen, before, after
            )
        gaps = gap_logits.masked_fill(gap_mask, -torch.inf).softmax(dim=-1)
        with torch.no_grad():
            gap = gaps.argmax(dim=-1) if greedy else sample_actions(gaps)
        if track_log_likelihood:
            gap_probability = gaps.gather(-1, gap[..., None]).squeeze(-1)
            likelihood = likelihood + gap_probability.clamp_min(1e-30).log()

        remapped = route_positions - (route_positions > gap[..., None]).long()
        routes = torch.where(
            route_positions == gap[..., None] + 1, node, routes.gather(-1, remapped)
        )
        visited = visited.scatter(-1, node, True)
        nearest = torch.minimum(nearest, gather_nodes(cache.distance, chosen))
        last = chosen
    return route_lengths(coords, routes), routes, likelihood


def paired_pickup_logits(pickup, delivery, shared, *, greedy=False):
    """Reduce all legal delivery gaps for each pickup gap in linear space and time."""
    reverse_delivery = delivery.flip(-1)
    if greedy:
        suffix = reverse_delivery.cummax(dim=-1).values.flip(-1)
    else:
        suffix = reverse_delivery.logcumsumexp(dim=-1).flip(-1)
    strictly_later = torch.cat(
        (suffix[..., 1:], torch.full_like(suffix[..., :1], -torch.inf)), dim=-1
    )
    separate = pickup + strictly_later
    return torch.maximum(shared, separate) if greedy else torch.logaddexp(shared, separate)


def paired_delivery_logits(pickup, delivery, shared, chosen_pickup):
    positions = torch.arange(delivery.size(-1), device=delivery.device)
    gap = chosen_pickup[..., None]
    separate = pickup.gather(-1, gap) + delivery
    return torch.where(positions == gap, shared, separate).masked_fill(positions < gap, -torch.inf)


def paired_insertion_rollout(
    policy, coords, cache, candidates, *, greedy, forced_starts, track_log_likelihood
):
    batch_size, nodes, _ = coords.shape
    pairs = (nodes - 1) // 2
    batch = torch.arange(batch_size, device=coords.device)[:, None, None]
    positions = torch.arange(nodes + 1, device=coords.device)
    routes = torch.zeros(
        (batch_size, candidates, nodes + 1), dtype=torch.long, device=coords.device
    )
    used = torch.zeros_like(routes[..., :pairs], dtype=torch.bool)
    depot = torch.ones_like(used[..., :1])
    last_pickup = last_delivery = routes[..., 0]
    nearest = gather_nodes(cache.distance, last_pickup)
    scale = cache.insertion_scale[:, None, None]
    edges = cache.insertion_edges
    contributions = cache.insertion_moments
    remaining = contributions.sum(dim=1)[:, None]
    likelihood = coords.new_zeros((batch_size, candidates))

    for step in range(pairs):
        if step == 0 and forced_starts is not None:
            chosen = forced_starts[None, :].expand(batch_size, -1)
        else:
            excluded = torch.cat((depot, used, used), dim=-1)
            context = gather_nodes(cache.opposite_path, last_delivery)
            mixture = policy._mixture(cache, routes[..., 1], last_pickup, excluded, context)
            log_nodes = mixture.clamp_min(1e-30).log()
            pair_logits = (log_nodes[..., 1 : pairs + 1] + log_nodes[..., pairs + 1 :]) / (
                2 * 0.85
            ) - 0.5 * scale * (nearest[..., 1 : pairs + 1] + nearest[..., pairs + 1 :])
            pair_logs = pair_logits.masked_fill(used, -torch.inf).log_softmax(dim=-1)
            with torch.no_grad():
                index = pair_logs.argmax(dim=-1) if greedy else sample_actions(pair_logs.exp())
            if track_log_likelihood:
                likelihood = likelihood + pair_logs.gather(-1, index[..., None]).squeeze(-1)
            chosen = index + 1

        partner = chosen + pairs
        pickup, delivery = chosen[..., None], partner[..., None]
        before = routes[..., : 2 * step + 1]
        after = routes[..., 1 : 2 * step + 2]
        remaining = (
            remaining
            - contributions[batch.squeeze(-1), chosen]
            - contributions[batch.squeeze(-1), partner]
        )
        removed = edges[batch, before, after]
        first_edge = edges[batch, before, pickup]
        last_edge = edges[batch, delivery, after]
        pickup_scores = first_edge + edges[batch, pickup, after] - removed
        delivery_scores = edges[batch, before, delivery] + last_edge - removed
        shared_scores = first_edge + edges[batch, pickup, delivery] + last_edge - removed
        pickup_scores = pickup_scores + policy.insertion_context_bias(
            cache, remaining, chosen, before, after
        )
        delivery_scores = delivery_scores + policy.insertion_context_bias(
            cache, remaining, partner, before, after
        )
        # In a shared gap, the paired customer is one of each new customer's neighbors.
        shared_scores = (
            shared_scores
            + policy.insertion_context_bias(cache, remaining, chosen, before, delivery)
            + policy.insertion_context_bias(cache, remaining, partner, pickup, after)
        )

        pickup_logits = paired_pickup_logits(
            pickup_scores, delivery_scores, shared_scores, greedy=greedy
        )
        with torch.no_grad():
            pickup_gap = (
                pickup_logits.argmax(dim=-1)
                if greedy
                else sample_actions(pickup_logits.softmax(dim=-1))
            )
        delivery_logits = paired_delivery_logits(
            pickup_scores, delivery_scores, shared_scores, pickup_gap
        )
        with torch.no_grad():
            delivery_gap = (
                delivery_logits.argmax(dim=-1)
                if greedy
                else sample_actions(delivery_logits.softmax(dim=-1))
            )
        if track_log_likelihood:
            if greedy:
                pickup_logits = paired_pickup_logits(pickup_scores, delivery_scores, shared_scores)
            pickup_log = (
                pickup_logits.log_softmax(dim=-1).gather(-1, pickup_gap[..., None]).squeeze(-1)
            )
            delivery_log = (
                delivery_logits.log_softmax(dim=-1).gather(-1, delivery_gap[..., None]).squeeze(-1)
            )
            likelihood = likelihood + pickup_log + delivery_log

        pickup_slot = pickup_gap[..., None] + 1
        delivery_slot = delivery_gap[..., None] + 2
        remapped = (
            positions - (positions >= pickup_slot).long() - (positions >= delivery_slot).long()
        )
        routes = torch.where(positions == pickup_slot, pickup, routes.gather(-1, remapped))
        routes = torch.where(positions == delivery_slot, delivery, routes)
        used = used.scatter(-1, pickup - 1, True)
        nearest = torch.minimum(nearest, gather_nodes(cache.distance, chosen))
        nearest = torch.minimum(nearest, gather_nodes(cache.distance, partner))
        last_pickup, last_delivery = chosen, partner
    return route_lengths(coords, routes), routes, likelihood


def rollout(
    policy,
    coords,
    cache,
    candidates,
    *,
    greedy=False,
    forced_starts=None,
    track_log_likelihood=False,
):
    if getattr(policy, "paired_insertion", False):
        return paired_insertion_rollout(
            policy,
            coords,
            cache,
            candidates,
            greedy=greedy,
            forced_starts=forced_starts,
            track_log_likelihood=track_log_likelihood,
        )
    if getattr(policy, "insertion", False):
        return insertion_rollout(
            policy,
            coords,
            cache,
            candidates,
            greedy=greedy,
            forced_starts=forced_starts,
            track_log_likelihood=track_log_likelihood,
        )
    if getattr(policy, "two_ended", False):
        return two_ended_rollout(
            policy,
            coords,
            cache,
            candidates,
            greedy=greedy,
            forced_starts=forced_starts,
            track_log_likelihood=track_log_likelihood,
        )
    batch_size, nodes, _ = coords.shape
    count = (nodes - 1) // 2
    last = torch.zeros((batch_size, candidates), dtype=torch.long, device=coords.device)
    first = last
    visited = torch.zeros((batch_size, candidates, nodes), dtype=torch.bool, device=coords.device)
    visited[..., 0] = True
    ll = coords.new_zeros((batch_size, candidates))
    path = [last]
    for step in range(nodes - 1):
        if step == 0 and forced_starts is not None:
            chosen = forced_starts[None, :].expand(batch_size, -1)
        else:
            excluded = torch.cat(
                (
                    visited[..., : count + 1],
                    visited[..., count + 1 :] | ~visited[..., 1 : count + 1],
                ),
                -1,
            )
            probabilities = policy.probabilities(cache, first, last, excluded)
            if greedy:
                chosen = probabilities.argmax(dim=-1)
            else:
                with torch.no_grad():
                    chosen = sample_actions(probabilities)
            if track_log_likelihood:
                selected = probabilities.gather(-1, chosen[..., None]).squeeze(-1)
                ll = ll + selected.clamp_min(torch.finfo(selected.dtype).tiny).log()
        if step == 0:
            first = chosen
        visited = visited.scatter(-1, chosen[..., None], True)
        path.append(chosen)
        last = chosen
    path.append(path[0])
    routes = torch.stack(path, dim=-1)
    return route_lengths(coords, routes), routes, ll


def decode_budgets(policy, coords, budgets, chunk, *, cache=None):
    """Share the encoding and take nested prefixes with greedy as an incumbent."""
    if cache is None:
        cache = policy.encode(coords)
    best, routes, _ = rollout(policy, coords, cache, 1, greedy=True)
    best = best[:, 0]
    routes = routes[:, 0]
    outputs = {0: (best, routes)}
    rows = torch.arange(coords.size(0), device=coords.device)
    drawn = 0
    for budget in sorted(set(budgets) - {0}):
        while drawn < budget:
            count = min(chunk, budget - drawn)
            costs, candidate, _ = rollout(policy, coords, cache, count)
            cost, index = costs.min(dim=1)
            wins = cost < best
            best = torch.minimum(best, cost)
            routes = torch.where(wins[:, None], candidate[rows, index], routes)
            drawn += count
        outputs[budget] = best, routes
    return outputs
