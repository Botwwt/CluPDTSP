import torch
from torch import nn
from .successor_value import distmat


class EdgeSupport(nn.Module):
    def __init__(self, width, learned=True):
        super().__init__()
        self.learned = learned
        self.node = nn.Linear(width, 24) if learned else None
        self.edge = nn.Sequential(
            nn.Linear(12 + (48 if learned else 0), 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, xy, h):
        b, n, _ = xy.shape
        cost = distmat(xy)
        ids = torch.arange(n, device=xy.device)
        nearest = cost.masked_fill(torch.eye(n, device=xy.device, dtype=torch.bool), torch.inf)
        rank = nearest.argsort(dim=-1, stable=True).argsort(dim=-1, stable=True).to(xy.dtype)
        sorted_distance = nearest.topk(2, dim=-1, largest=False).values
        local = sorted_distance.mean(-1).clamp_min(1e-6)
        scale = torch.sqrt(local[:, None, :] * local[:, :, None])
        delta = xy[:, None, :, :] - xy[:, :, None, :]
        center = xy[:, 1:].mean(1, keepdim=True)
        radial = torch.linalg.vector_norm(xy - center, dim=-1)
        depot = cost[:, 0]
        diag = (ids == 0).to(xy.dtype)
        shape = torch.stack(
            (
                (cost / scale).log1p(),
                torch.minimum(rank, rank.transpose(1, 2)).log1p(),
                torch.maximum(rank, rank.transpose(1, 2)).log1p(),
                delta[..., 0].abs() / scale,
                delta[..., 1].abs() / scale,
                radial[:, None, :] + radial[:, :, None],
                (radial[:, None, :] - radial[:, :, None]).abs(),
                depot[:, None, :] + depot[:, :, None],
                (depot[:, None, :] - depot[:, :, None]).abs(),
                (local[:, None, :] - local[:, :, None]).abs() / scale,
                (diag[:, None] + diag[None, :]).expand(b, -1, -1),
                (xy[:, None, :, 0] + xy[:, :, None, 0]) * 0.5,
            ),
            -1,
        )
        if self.node is not None:
            v = self.node(h)
            avg = (v[:, :, None] + v[:, None]) / 2
            change = (v[:, :, None] - v[:, None]).abs()
            shape = torch.cat((shape, avg, change), -1)
        return self.edge(shape).squeeze(-1)


@torch.inference_mode()
def priorities(actor, model, xy):
    b, n, _ = xy.shape
    requests = (n - 1) // 2
    ids = torch.arange(requests + 1, device=xy.device)
    pick = ids
    drop = torch.where(ids > 0, ids + requests, ids)
    h = actor.encode_nodes(xy)[0]
    role = torch.stack((pick, drop))
    scores = model(xy[:, role].flatten(0, 1), h[:, role].flatten(0, 1)).reshape(
        b, 2, requests + 1, requests + 1
    )
    return scores
