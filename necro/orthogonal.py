"""Orthogonal gradient projection — the third plumbing mechanism."""

import torch


def project_gradients_orthogonal(model, epsilon=1e-6):
    """
    Project each complex weight's gradient orthogonal to the weight rows.

    For each output row i:
        proj_i = <W_i, G_i> / ||W_i||^2
        G_i_new = G_i - proj_i * W_i

    Strips the component of the gradient that lies along the existing
    weight direction. Only genuinely orthogonal additions accumulate.

    Call after loss.backward() and before optimizer.step().
    """
    for name, param in model.named_parameters():
        if param.grad is not None and param.is_complex() and param.dim() >= 2:
            W = param.data
            G = param.grad.data
            norm = torch.sum(W.abs() ** 2, dim=1, keepdim=True) + epsilon
            proj = torch.sum((W.conj() * G).real, dim=1, keepdim=True) / norm
            param.grad.data = G - proj * W