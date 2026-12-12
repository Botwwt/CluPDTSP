"""Adapters to pinned upstream Heter-AM and POMO releases."""

import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn

from construction import gather_nodes


UPSTREAM = {
    "Heter-AM": ("https://github.com/jingwenli0312/Heterogeneous-Attentions-PDP-DRL.git",
                 "1529bb2be6197ad1add881b33d22c0ad5576efea"),
    "POMO": ("https://github.com/yd-kwon/POMO.git",
             "d7c3d6ea580499a53e874fe9e065f69e799a8551"),
    "PDP-NCS": ("https://github.com/dtkon/PDP-NCS.git",
                "2f916192a363cc817e4f8cd107401f351577e635"),
    "PDP-N2S": ("https://github.com/yining043/PDP-N2S.git",
                "53429a0312bb94b9189c140ff9136b5fe696ed9c"),
}


def upstream_imports(root, name):
    path = Path(root).resolve() / name
    if not path.is_dir():
        raise FileNotFoundError(f"Clone the pinned {name} source under {root}")
    sys.path.insert(0, str(path))


class PomoPDP(nn.Module):
    """The upstream TSP policy with a depot and a precedence-constrained rollout."""

    def __init__(self, root, width=128, layers=6, heads=8):
        super().__init__()
        path = Path(root) / "POMO" / "NEW_py_ver" / "TSP" / "POMO" / "TSPModel.py"
        spec = importlib.util.spec_from_file_location("pdtsp_pomo_model", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.model = module.TSPModel(embedding_dim=width, sqrt_embedding_dim=width ** 0.5,
                                     encoder_layer_num=layers, qkv_dim=width // heads,
                                     head_num=heads, logit_clipping=10,
                                     ff_hidden_dim=4 * width, eval_type="argmax")

    def encode(self, coords):
        encoded = self.model.encoder(coords)
        self.model.decoder.set_kv(encoded)
        return encoded

    def probabilities(self, encoded, first, last, excluded):
        decoder = self.model.decoder
        decoder.set_q1(gather_nodes(encoded, first))
        mask = torch.zeros_like(excluded, dtype=encoded.dtype).masked_fill(excluded, -torch.inf)
        return decoder(gather_nodes(encoded, last), ninf_mask=mask)


class HeterAM(nn.Module):
    """Preserve the upstream encoder and logits while batching multiple trajectories."""

    def __init__(self, root, width=128, layers=3, heads=8):
        super().__init__()
        upstream_imports(root, "Heter-AM")
        from nets.attention_model import AttentionModel
        from problems.pdp.problem_pdp import PDP

        self.model = AttentionModel(width, width, PDP, n_encode_layers=layers, n_heads=heads)

    def encode(self, coords):
        data = {"depot": coords[:, 0], "loc": coords[:, 1:]}
        embeddings, _ = self.model.embedder(self.model._init_embed(data))
        return self.model._precompute(embeddings)

    def probabilities(self, fixed, first, last, excluded):
        model = self.model
        query = fixed.context_node_projected + model.project_step_context(
            gather_nodes(fixed.node_embeddings, last))
        # The upstream multiply broadcasts K/V over the trajectory axis.
        logits, _ = model._one_to_many_logits(query, fixed.glimpse_key, fixed.glimpse_val,
                                             fixed.logit_key, excluded)
        return logits.softmax(dim=-1)
