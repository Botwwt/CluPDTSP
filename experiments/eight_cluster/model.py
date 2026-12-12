"""CAADRL with a spatial affinity encoder and a candidate-wise feasible frontier."""

from dataclasses import dataclass
from math import log, sqrt

import torch
from torch import nn
from torch.nn import functional as F

from benchmark import MODEL_VARIANTS
from construction import gather_nodes


def coordinate_affinity(customers):
    """Adaptive, count-free neighborhoods from coordinates alone."""
    nodes = customers.size(1)
    squared = (customers[:, :, None] - customers[:, None, :]).square().sum(dim=-1)
    self_edges = torch.eye(nodes, dtype=torch.bool, device=customers.device)
    nearest = squared.masked_fill(self_edges, torch.inf).topk(min(3, nodes - 1), largest=False).values.sqrt()
    typical = nearest[..., 0].median(dim=-1, keepdim=True).values.clamp_min(1e-5)
    radius = (nearest[..., 0].clamp_min(typical * 0.15) * nearest[..., -1].clamp_min(typical * 0.15)).sqrt()
    scaled = squared / (radius[..., None] * radius[:, None])
    # Work in log space so even a very isolated node has finite neighbor weights.
    direct = (-0.5 * scaled).masked_fill(self_edges, -torch.inf).softmax(dim=-1)
    local = (direct + torch.bmm(direct, direct)).masked_fill(self_edges, 0)
    local = local / local.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return local, radius, typical


class EncoderLayer(nn.Module):
    def __init__(self, width, heads, variant):
        super().__init__()
        self.heads = heads
        self.global_attention = None if variant == "no-global" else nn.MultiheadAttention(width, heads, batch_first=True)
        self.cluster_attention = None if variant == "no-cluster" else nn.MultiheadAttention(width, heads, batch_first=True)
        self.fusion = nn.Linear(width, width) if self.global_attention and self.cluster_attention else None
        self.cluster_residual = variant == "cluster-residual"
        if self.cluster_residual:
            nn.init.zeros_(self.fusion.weight)
            nn.init.constant_(self.fusion.bias, -2.197224577)
        self.attention_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))
        self.output_norm = nn.LayerNorm(width)

    def forward(self, h, spatial_bias, local_prior=None):
        if self.global_attention is None:
            update = self.cluster_attention(h, h, h, attn_mask=spatial_bias, need_weights=False)[0]
        elif self.cluster_attention is None:
            update = self.global_attention(h, h, h, need_weights=False)[0]
        else:
            global_value = self.global_attention(h, h, h, need_weights=False)[0]
            local_value = self.cluster_attention(h, h, h, attn_mask=spatial_bias, need_weights=False)[0]
            gate_logits = self.fusion(h)
            if local_prior is not None:
                gate_logits = gate_logits + local_prior
            gate = gate_logits.sigmoid()
            update = local_value + gate * global_value if self.cluster_residual else torch.lerp(global_value, local_value, gate)
        h = self.attention_norm(h + update)
        return self.output_norm(h + self.mlp(h))


@dataclass
class Encoded:
    first: torch.Tensor
    last: torch.Tensor
    context: torch.Tensor
    keys: torch.Tensor
    spatial_bias: torch.Tensor
    distance: torch.Tensor
    depot_distance: torch.Tensor
    affinity_columns: torch.Tensor
    unlock: torch.Tensor
    initial: torch.Tensor
    partner: torch.Tensor
    pairs: int


class MultiClusterCAADRL(nn.Module):
    def __init__(self, variant="full", width=128, layers=6, heads=8):
        super().__init__()
        if variant not in MODEL_VARIANTS:
            raise ValueError(f"Unknown CAADRL variant: {variant}")
        self.variant = variant
        self.heads = heads
        self.width = width
        self.node_embedding = nn.Linear(11, width)
        self.layers = nn.ModuleList(EncoderLayer(width, heads, variant) for _ in range(layers))
        self.first_key = nn.Linear(width, width, bias=False)
        self.last_key = nn.Linear(width, width, bias=False)
        self.context = nn.Linear(width, width, bias=False)
        self.query_norm = nn.LayerNorm(width)
        self.pointer_queries = nn.Linear(width, 2 * width, bias=False)
        self.pointer_keys = nn.Linear(width, width, bias=False)
        self.frontier_query = nn.Linear(width, 8) if variant != "no-refresh" else None
        self.mix = nn.Linear(width, 1) if variant != "static-mix" else None
        if self.mix is not None:
            nn.init.zeros_(self.mix.bias)
        self.geometry = nn.Parameter(torch.tensor([0.0, -1.2, 0.0, -0.7, -2.3]))

    def encode(self, xy):
        batch, nodes, _ = xy.shape
        pairs = (nodes - 1) // 2
        center = xy[:, 1:].mean(dim=1, keepdim=True)
        scale = (xy[:, 1:] - center).square().sum(dim=-1).mean(dim=-1).sqrt().clamp_min(1e-6)
        points = (xy - center) / scale[:, None, None]
        customers = points[:, 1:]
        affinity, radius, typical = coordinate_affinity(customers)
        local_center = torch.bmm(affinity, customers)
        relative = (customers - local_center) / (radius[..., None] + typical[..., None])
        partner = torch.cat((torch.zeros(1, dtype=torch.long, device=xy.device),
                             torch.arange(pairs + 1, nodes, device=xy.device),
                             torch.arange(1, pairs + 1, device=xy.device)))
        displacement = points[:, partner] - points
        role = torch.arange(nodes, device=xy.device)
        role = torch.stack(((role > 0) & (role <= pairs), role > pairs), dim=-1)
        depot_dist = (points - points[:, :1]).norm(dim=-1)
        features = torch.cat((points, F.pad(relative, (0, 0, 1, 0)), displacement,
                              role.to(xy.dtype)[None].expand(batch, -1, -1), depot_dist[..., None],
                              displacement.norm(dim=-1, keepdim=True),
                              F.pad((radius / typical).log(), (1, 0))[..., None]), dim=-1)
        h = self.node_embedding(features)
        matrix = F.pad(affinity, (1, 0, 1, 0))
        spatial = torch.log1p((nodes - 1) * matrix)
        has_spatial_attention = self.variant not in ("no-cluster", "unbiased-attention")
        attn_bias = spatial.repeat_interleave(self.heads, dim=0) if has_spatial_attention else None
        local_prior = None
        if self.variant == "affinity-gated":
            neighbors = max(nodes - 2, 2)
            concentration = neighbors * affinity.square().sum(dim=-1)
            normalized = concentration.clamp_min(1.0).log() / log(neighbors)
            local_prior = F.pad(normalized, (1, 0))[..., None]
        for layer in self.layers:
            h = layer(h, attn_bias, local_prior)
        distance = (points[:, :, None] - points[:, None, :]).norm(dim=-1) / typical[:, :, None]
        ids = torch.arange(nodes, device=xy.device)
        unlock = matrix[:, ids, partner] * role[:, 0]
        pickup = matrix[..., 1:pairs + 1].sum(dim=-1)
        delivery = matrix[..., pairs + 1:].sum(dim=-1)
        initial = torch.stack((pickup, torch.zeros_like(pickup), delivery), dim=-1)
        return Encoded(self.first_key(h), self.last_key(h), self.context(h.mean(dim=1, keepdim=True)),
                       self.pointer_keys(h).transpose(1, 2), spatial, distance, distance[:, 0],
                       matrix.transpose(1, 2).contiguous(), unlock, initial, partner, pairs)

    def initial_frontier(self, encoded, width):
        if self.frontier_query is None:
            return None
        return encoded.initial[:, None].expand(-1, width, -1, -1)

    def advance_frontier(self, encoded, frontier, chosen):
        if self.variant == "fixed-frontier":
            return frontier
        batch = torch.arange(len(chosen), device=chosen.device)[:, None]
        pickup = (chosen <= encoded.pairs)[..., None]
        removed = encoded.affinity_columns[batch, chosen]
        unlocked = encoded.affinity_columns[batch, encoded.partner[chosen]] * pickup
        change = torch.stack((-removed * pickup, unlocked - removed * ~pickup, -unlocked), dim=-1)
        return frontier + change

    def probabilities(self, encoded, first, last, excluded, frontier):
        query = self.query_norm(gather_nodes(encoded.first, first) + gather_nodes(encoded.last, last)
                                + encoded.context)
        batch, lanes, _ = query.shape
        pointer = self.pointer_queries(query).reshape(batch, lanes * 2, self.width)
        score = torch.bmm(pointer, encoded.keys).reshape(batch, lanes, 2, -1) / sqrt(self.width)
        locations = torch.arange(batch, device=query.device)[:, None]
        gate = self.mix(query) if self.mix is not None else None
        if frontier is not None:
            pickup, delivery, locked = frontier.clamp_min(0).unbind(dim=-1)
            successor_delivery = delivery + encoded.unlock[:, None]
            total = pickup + delivery + locked
            signal = torch.stack((pickup, successor_delivery, total, successor_delivery / (0.1 + total)), dim=-1)
            coefficients = self.frontier_query(query).reshape(batch, lanes, 2, 4)
            score = score + torch.einsum("brck,brnk->brcn", coefficients, signal)
            if gate is not None:
                ready = (pickup + delivery).gather(-1, last[..., None])
                gate = gate + (0.2 + 2.0 * ready).log()
        proximity, cross_proximity, local_scale, cross_scale, closure = self.geometry.clamp(-5, 3).exp().unbind()
        spatial = encoded.spatial_bias[locations, last]
        step_distance = encoded.distance[locations, last]
        closing = encoded.depot_distance[:, None] - encoded.depot_distance[locations, last][..., None]
        cost = 10.0 * score.tanh() - closure * closing[:, :, None]
        local = cost[:, :, 0] + local_scale * spatial - proximity * step_distance
        cross = cost[:, :, 1] - cross_scale * spatial - cross_proximity * step_distance
        local = local.masked_fill(excluded, -torch.inf).softmax(dim=-1)
        cross = cross.masked_fill(excluded, -torch.inf).softmax(dim=-1)
        probability = torch.lerp(cross, local, gate.sigmoid() if gate is not None else 0.5)
        # A small feasible exploration mass is shared by all decode modes.
        feasible = (~excluded).to(probability.dtype)
        return 0.98 * probability + 0.02 * feasible / feasible.sum(dim=-1, keepdim=True)
