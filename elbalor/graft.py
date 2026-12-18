"""Helpers to bolt ArchD (Pearl Rungs 1-3) onto a frozen decoder model.

This is glue, not architecture: the architecture lives in ``ArchD_MLP`` /
``ArchD_STDP_Linear`` above. The helper only attaches an ``ArchD_MLP`` as an
additive residual branch on the top N layers, mirroring how Phantom Gate and
the complex QSA graft attach. The branch is not a child of the model, so its
parameters are saved and loaded separately.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn

from .model import ArchD_MLP


class ArchDBranch(nn.Module):
    """One ArchD MLP wrapped as a residual branch (small init at step 0)."""

    def __init__(self, d_model, hidden_dims=None, task_bias_mode="none",
                 inference_learning=True, init_scale=1e-4, **layer_kwargs):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = (d_model, d_model)
        self.d_model = d_model
        self.mlp = ArchD_MLP(
            input_dim=d_model, hidden_dims=hidden_dims, output_dim=d_model,
            task_bias_mode=task_bias_mode, inference_learning=inference_learning,
            p_min=0.0, **layer_kwargs)
        for head in self.mlp.heads:
            nn.init.normal_(head.weight, std=init_scale)
            nn.init.zeros_(head.bias)

    def forward(self, h):
        x = h.reshape(-1, self.d_model)
        out = self.mlp(x)
        return out.reshape(h.shape).to(h.dtype)


def _blocks(model):
    for attr in ("model", "transformer", "base_model"):
        inner = getattr(model, attr, None)
        if inner is None:
            continue
        layers = getattr(inner, "layers", None)
        if layers is None:
            layers = getattr(inner, "h", None)
        if layers is not None:
            return layers
    return None


def apply_archd_mlp_branch(model, num_upper_layers=4, hidden_dims=None,
                           task_bias_mode="none", inference_learning=True,
                           init_scale=1e-4, **layer_kwargs):
    """Attach one ArchDBranch to each of the top N decoder layers.

    Returns the list of branches. The caller must add them to the optimizer
    by hand (they are not children of ``model``).
    """
    blocks = _blocks(model)
    if blocks is None:
        raise AttributeError("no decoder layer list found (model.model.layers)")
    d_model = int(getattr(model.config, "hidden_size"))
    branches = []
    for idx in range(max(0, len(blocks) - num_upper_layers), len(blocks)):
        base = blocks[idx]
        branch = ArchDBranch(
            d_model, hidden_dims=hidden_dims, task_bias_mode=task_bias_mode,
            inference_learning=inference_learning, init_scale=init_scale,
            **layer_kwargs)
        anchor = next(base.parameters(), None)
        if anchor is not None:
            branch.to(device=anchor.device)
            # ArchD internals must stay float32 (complex64); never cast to
            # the host dtype (half), or the complex matmuls break.

        def hook(_module, _inputs, output, branch=branch):
            # The branch is not a child of `model`, so .train()/.eval() do
            # not propagate to it. Mirror the host layer's mode so ArchD's
            # gradient hook is only registered while gradients are live.
            branch.train(_module.training)
            if isinstance(output, tuple):
                h, rest = output[0], output[1:]
                return (h + branch(h),) + tuple(rest)
            return output + branch(output)

        base.register_forward_hook(hook)
        branches.append(branch)
    return branches


def save_archd_branch(branches, folder):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "archd_branch.pt")
    torch.save({
        "count": len(branches),
        "state": {f"branch{i}": b.state_dict() for i, b in enumerate(branches)},
    }, path)
    return path


def load_archd_branch(model, folder):
    path = os.path.join(folder, "archd_branch.pt")
    if not os.path.exists(path):
        return []
    blob = torch.load(path, map_location="cpu", weights_only=False)
    branches = apply_archd_mlp_branch(model, num_upper_layers=int(blob["count"]))
    for i, branch in enumerate(branches):
        branch.load_state_dict(blob["state"][f"branch{i}"])
    return branches


def archd_param_report(branches):
    n = sum(p.numel() for b in branches for p in b.parameters())
    return f"{len(branches)} branches . {n:,} params"
