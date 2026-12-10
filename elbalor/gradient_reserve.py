"""Where the refused gradient goes.

ArchD splits every incoming gradient into an accepted part (``g * p``, which
reaches the weight) and a blocked part (``g * (1 - p)``, which does not).
``phase_mem`` already consumes the blocked *magnitude* — one scalar per
feature — and that is enough to move a phase. It is not enough to remember
*which way* the refusal pointed: ``+0.7`` and ``-0.7`` have the same magnitude
and opposite meaning, so a magnitude channel cannot tell a reversal from a
repeat.

``GradientReserve`` keeps the vector, and keeps direction and mass in separate
channels so decay can bleed off energy without smearing the direction:

    v <- phi * v + (1 - phi) * sum_t blocked        direction carrier
    m <- phi * m + (1 - phi) * |sum_t blocked|      mass carrier

Releasing it routes the unit direction through a fixed semi-orthogonal map into
the compressed memory space and returns the update

    dC = mean(m) * (u 1^T + 1 u^T) / 2 ,   u = normalize(P^T v_hat)

which is the shape ``_update_C_do`` expects, and is symmetric so it survives
that method's symmetric free-column mask. Note the deliberate absence of
``u u^T``: an outer product of a vector with itself is *sign-blind* —
``u u^T == (-u)(-u)^T`` — so a refused gradient and its exact opposite would
write the same matrix. The two-term form is linear in ``u``, so reversing the
refusal reverses the update. It lands in the **interventional**
matrix, never in ``weight``: the frozen base stays frozen, and the refused
gradient becomes an association the neuron can act on instead of a number that
gets thrown away.

Nothing here touches ``phase_mem``, ``C_obs``, ``C_struct`` or the thermal
state. Those are separate states and stay that way.
"""

from __future__ import annotations

import torch

__all__ = ["GradientReserve"]


class GradientReserve:
    """Direction-preserving store for the gradients permeability ``p`` blocked.

    Args:
        out_features: width of the blocked gradient's last axis.
        small_dim: side length of the compressed memory matrices (``C_do``).
        phi: decay applied per accumulation step.
        device, dtype: where the state lives.
        seed: fixes the release projection; reuse it to compare runs.
    """

    def __init__(self, out_features, small_dim, phi=0.99, device=None,
                 dtype=torch.float32, seed=0):
        self.out_features = int(out_features)
        self.small_dim = int(small_dim)
        self.phi = float(phi)
        self.device = device or "cpu"
        self.dtype = dtype

        self.vector = torch.zeros(self.out_features, device=self.device,
                                  dtype=dtype)
        self.mass = torch.zeros(self.out_features, device=self.device,
                                dtype=dtype)

        # Fixed semi-orthogonal release map. QR of a seeded Gaussian, so the
        # columns are orthonormal and the projection is an isometry onto the
        # compressed subspace: directions are preserved, not squashed.
        gen = torch.Generator(device="cpu").manual_seed(seed)
        raw = torch.randn(self.out_features, self.small_dim, generator=gen,
                          dtype=torch.float64)
        q, _ = torch.linalg.qr(raw)
        self.proj = q[:, :self.small_dim].to(device=self.device, dtype=dtype)

    # -- accumulation ----------------------------------------------------
    def accumulate(self, grad, p=None):
        """Fold one batch of gradients in. Returns ``(blocked_sum, |blocked|)``.

        ``grad`` is ``(..., out_features)``; ``p`` is the permeability the
        layer used, either ``(out_features,)`` or broadcastable to ``grad``.
        Reduce every axis except the last, so a ``(B, out_features)`` hook and
        a ``(B, T, out_features)`` map both work.
        """
        g = grad.detach().to(self.device, self.dtype)
        if p is not None:
            pp = p.detach().to(self.device, self.dtype)
            if pp.dim() == 1:
                pp = pp.unsqueeze(0)
            g = g * (1.0 - pp)
        dims = tuple(range(g.dim() - 1))
        s = g.sum(dim=dims) if dims else g
        mag = g.abs().sum(dim=dims) if dims else g.abs()

        self.vector.mul_(self.phi).add_(s, alpha=1.0 - self.phi)
        self.mass.mul_(self.phi).add_(mag, alpha=1.0 - self.phi)
        return s, mag

    # -- readout ---------------------------------------------------------
    def direction(self):
        """Unit vector of the refused direction (zeros if nothing was refused)."""
        n = self.vector.norm()
        if float(n) <= 1e-12:
            return torch.zeros_like(self.vector)
        return self.vector / n

    def projected(self):
        """The direction mapped into the compressed space, unit-normalised."""
        u = self.proj.t() @ self.direction()
        n = u.norm()
        if float(n) <= 1e-12:
            return torch.zeros(self.small_dim, device=self.device, dtype=self.dtype)
        return u / n

    def delta_C(self):
        """The interventional update: ``mean(m) * (u 1^T + 1 u^T) / 2``.

        Linear in the refused direction, so its sign is carried through; see
        the module docstring for why the outer product with itself is wrong.
        """
        u = self.projected()
        mass = self.mass.mean()
        ones = torch.ones_like(u)
        return 0.5 * mass * (torch.outer(u, ones) + torch.outer(ones, u))

    def release_into(self, layer, psi_scale=1.0):
        """Write the reserve into a layer's ``C_do`` and reset it.

        Returns ``True`` when the layer exposed ``_update_C_do`` (i.e. it is an
        ArchD-family neuron), ``False`` otherwise — in which case nothing was
        consumed and the reserve is left intact.
        """
        update = getattr(layer, "_update_C_do", None)
        if update is None:
            return False
        dC = self.delta_C()
        if not torch.isfinite(dC).all() or float(dC.abs().max()) == 0.0:
            return False

        # The memory matrices are complex; the reserve is a real gradient, so
        # it enters on the real axis with no imaginary claim.
        anchor = getattr(layer, "C_do_real", None)
        if anchor is not None:
            real = dC.to(device=anchor.device, dtype=anchor.dtype)
            dC = torch.complex(real, torch.zeros_like(real))

        update(dC, psi_scale)
        self.reset(keep_proj=True)
        return True

    # -- lifecycle -------------------------------------------------------
    def reset(self, keep_proj=True):
        self.vector.zero_()
        self.mass.zero_()
        if not keep_proj:
            self.proj = torch.zeros_like(self.proj)
        return self

    def state_dict(self):
        return {"vector": self.vector.detach().clone(),
                "mass": self.mass.detach().clone(),
                "proj": self.proj.detach().clone()}

    def load_state_dict(self, sd):
        self.vector.copy_(sd["vector"].to(self.device, self.dtype))
        self.mass.copy_(sd["mass"].to(self.device, self.dtype))
        if "proj" in sd:
            self.proj.copy_(sd["proj"].to(self.device, self.dtype))
        return self

    def to(self, device):
        self.vector = self.vector.to(device)
        self.mass = self.mass.to(device)
        self.proj = self.proj.to(device)
        self.device = device
        return self

    # -- construction ----------------------------------------------------
    @classmethod
    def from_layer(cls, layer, phi=0.99, seed=0):
        """Size a reserve from an ArchD-family layer."""
        out_features = int(layer.weight.shape[0])
        small_dim = int(layer.C_do_real.shape[0])
        dev = layer.weight.device
        return cls(out_features, small_dim, phi=phi, device=dev, seed=seed)

    def __repr__(self):
        return (f"GradientReserve(out_features={self.out_features}, "
                f"small_dim={self.small_dim}, phi={self.phi}, "
                f"|vector|={float(self.vector.norm()):.4f})")
