"""The Elbàlor neuron, as it actually is: three causal rungs, not one layer.

This wraps ``ArchD_STDP_Linear``, which owns:

  * ``NecroComplexActivation``: complex metabolic activation
    ``a = r * Phi(r) * exp(i(theta + phase_shift))`` with hand-derived
    Wirtinger backward. Energy never dies (Phi is the normal CDF), and only
    phase carries thermal history.
  * three complex memory matrices —
        ``C_obs``    rung 1, observational association  P(j | i)
        ``C_do``     rung 2, interventional effect     P(j | do(i))
        ``C_struct`` cross-domain invariant mechanisms
  * Pearl rung 3 as abduction-action-prediction:
        ``U = y_obs - f_obs(a_obs)``,  ``y_cf = f_do(a_do) + U``
  * complex STDP writes, thermal permeability, the autonomy gates
    (Boring-Shit Filter, Brain-Rot Shield) and inference-time continual
    learning — the base weights stay frozen while memory keeps writing.

What this module adds on top, and only this: the **ALS gate**. Adaptive Leaky
Spiking on the complex magnitude. It is the sparsity contract — a neuron that
fires often raises its own threshold — and it leaves phase untouched, so QSA's
``|<q|k>|^2`` readout is unaffected by how sparse the layer is.

Everything the neuron *thinks* lives in ``C_obs`` / ``C_do`` / ``C_struct``.
That is why "understand its own architecture" is a real claim here: the
self-model is stored in the same three matrices the neuron reasons with.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ._dtype import preserve_dtype_tracks
from .architecture_d import ArchD_STDP_Linear
from .causal_graph import CausalGraph

__all__ = ["ALSGate", "ALSComplexActivation", "ElbalorNeuron", "Rungs"]


class ALSGate(nn.Module):
    """Adaptive Leaky Spiking on |z|, phase-preserving.

    ``mask = s + leak * (1 - s)`` where ``s`` is the binary spike. Gradient
    flows through ``z`` unconditionally, so the gate shapes activations
    without ever blocking learning — that is what makes a spiking layer safe
    inside a trainable stack.
    """

    def __init__(self, channels, threshold=0.6, width=0.5, leak=0.1,
                 adaptation=0.02, target_rate=0.15):
        super().__init__()
        self.threshold = nn.Parameter(torch.full((channels,), float(threshold)))
        self.width = width
        self.leak = leak
        self.adaptation = adaptation
        self.target_rate = target_rate

    def forward(self, z):
        mag = z.abs()
        # Clone keeps autograd's saved tensor stable while the threshold adapts.
        thr = self.threshold.detach().clone()
        s = _surrogate(mag, thr, self.width)
        if self.training:
            with torch.no_grad():
                rate = s.mean(dim=tuple(range(s.dim() - 1)))
                self.threshold.add_(self.adaptation * (rate - self.target_rate))
                self.threshold.clamp_(0.05, 4.0)
        return z * (s + self.leak * (1.0 - s)), s

    def extra_repr(self):
        return (f"channels={self.threshold.numel()}, leak={self.leak}, "
                f"target_rate={self.target_rate}")


class _SP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mag, thr, width):
        ctx.save_for_backward(mag, thr)
        ctx.width = width
        return (mag > thr).to(mag.dtype)

    @staticmethod
    def backward(ctx, g):
        mag, thr = ctx.saved_tensors
        w = ctx.width
        return g * w * torch.sigmoid(w * (mag - thr)), None, None


def _surrogate(mag, thr, width=0.5):
    return _SP.apply(mag, thr, width)


# Backwards-compatible name: earlier code imported ALSComplexActivation.
class ALSComplexActivation(ALSGate):
    """Legacy alias for :class:`ALSGate`."""


class Rungs:
    """Names for Pearl's ladder, so the model can talk about its own reasoning."""

    ASSOCIATION = 1      # see:    C_obs
    INTERVENTION = 2     # do:     C_do
    COUNTERFACTUAL = 3   # imagine: abduction + action + prediction


class ElbalorNeuron(nn.Module):
    """QSA-shaped front end around ``ArchD_STDP_Linear``.

    Args:
        d_model: feature width.
        spike_threshold: initial ALS threshold.
        inference_learning: keep writing memory in eval (continual learning).
    """

    def __init__(self, d_model, spike_threshold=0.6, leak=0.1,
                 inference_learning=True, task_bias_mode="none"):
        super().__init__()
        self.d_model = d_model
        self.to_complex = nn.Linear(d_model, 2 * d_model)
        self.core = ArchD_STDP_Linear(
            d_model, d_model, num_tasks=None, task_bias_mode=task_bias_mode,
            inference_learning=inference_learning)
        self.gate = ALSGate(d_model, threshold=spike_threshold, leak=leak)
        self.out_proj = nn.Linear(2 * d_model, d_model)
        self._last_spikes = None
        self._last_act = None

    # -- dtype safety ----------------------------------------------------
    def _apply(self, fn, recurse=True):
        """Apply a cast or move without flattening the complex core.

        ``module.to(dtype=torch.bfloat16)`` converts complex64 parameters to
        bfloat16 and silently drops the imaginary part, after which the core
        fails on its first matmul. Every complex parameter is restored to
        complex64 afterwards, so the neuron survives any dtype cast a host
        model applies — fp16, bf16, fp32, in any order.
        """
        # The core is a complex module: it must stay complex64 with float32
        # companions, or ArchD's own ``torch.complex`` calls hit bf16 buffers
        # and fail. Bridging to the host dtype happens at forward's edges only.
        # The rule lives in ``_dtype`` so ArchD cannot drift away from it.
        return preserve_dtype_tracks(self, super()._apply, fn, recurse)

    # -- core ------------------------------------------------------------
    def _complexify(self, x):
        # ``to_complex`` is real-valued, so a complex tensor arriving from an
        # upstream complex graft would hit it with a dtype mismatch. The real
        # part is the only part a real projection can see; the imaginary stream
        # is carried by the core, which is already complex.
        if x.is_complex():
            x = x.real
        x = x.to(self.to_complex.weight.dtype)
        zr, zi = self.to_complex(x).chunk(2, dim=-1)
        # torch.complex has no bf16/fp16 kernel; the complex core always runs
        # in float32-derived complex64.
        return torch.complex(zr.float(), zi.float())

    def _run_core(self, c):
        """Run ArchD safely in inference.

        ``ArchD`` registers a gradient hook on its input while it is training
        or learning at inference. Under ``no_grad`` that input has no graph, so
        we hand it a throwing-away graph instead of disabling its memory writes.
        """
        if torch.is_grad_enabled() and self.training:
            return self.core(c)
        with torch.enable_grad():
            probe = c.detach().requires_grad_(True)
            return self.core(probe).detach()

    def forward(self, x, return_spikes=False):
        """x: (B, T, d_model) real -> (B, T, d_model) real."""
        lead = x.shape[:-1]
        c = self._complexify(x).reshape(-1, self.d_model)
        a = self._run_core(c)
        gated, s = self.gate(a)
        self._last_spikes = s.mean().detach()
        self._last_act = a.detach()
        merged = torch.cat([gated.real, gated.imag], dim=-1)
        merged = merged.to(self.out_proj.weight.dtype)
        out = self.out_proj(merged)
        out = out.reshape(*lead, self.d_model).to(x.dtype)
        return (out, s.reshape(*lead, -1)) if return_spikes else out

    # -- Pearl's rungs ---------------------------------------------------
    @torch.no_grad()
    def see(self, x):
        """Rung 1: association, read from ``C_obs`` through the normal forward."""
        return self.forward(x)

    @torch.no_grad()
    def do(self, x, feature, value=0.0):
        """Rung 2: ``E[effect | do(feature = value)]`` via ``C_do``."""
        a = self._activation_real(x)
        return self.core.do_query(a, feature, value)

    @torch.no_grad()
    def imagine(self, x, observed, feature, value=0.0, structural=False):
        """Rung 3: counterfactual — abduct, intervene, predict.

        ``observed`` is the outcome that actually happened, shaped
        ``(..., d_model)``: the evidence abduction subtracts.
        """
        a = self._activation_real(x)
        observed = torch.as_tensor(observed).reshape(-1, self.d_model)
        return self.core.counterfactual_query(a, observed, feature, value,
                                             use_structural=structural)

    def _activation_real(self, x):
        c = self._complexify(x).reshape(-1, self.d_model)
        return self._run_core(c).abs()

    # -- directed causal memory (0.2.7 core API, pass-through) -----------
    @torch.no_grad()
    def record_intervention(self, x_obs, x_do, feature, eta=1.0, tol=1e-6):
        """Record a real experiment ``do(feature = value)`` into ``C_do``.

        ``x_obs`` and ``x_do`` are inputs in the wrapper's d_model space
        (real or complex, any leading shape). ``feature`` is a memory-subspace
        index (``0 .. d_model // 4 - 1``). The write is the same directed total
        effect ``ArchD_STDP_Linear.record_intervention`` documents.
        """
        c_obs = self._complexify(x_obs).reshape(-1, self.d_model)
        c_do = self._complexify(x_do).reshape(-1, self.d_model)
        self.core.record_intervention(c_obs, c_do, feature, eta=eta, tol=tol)

    @torch.no_grad()
    def intervene(self, activation_real, feature, value):
        """Rung 2/3 readout: ``m + (value - m_feature) * C_do[feature]``."""
        return self.core.intervene(activation_real, feature, value)

    def override_belief(self, feature, target, value):
        return self.core.override_belief(feature, target, value)

    def forget_belief(self, feature, target=None):
        return self.core.forget_belief(feature, target)

    def causal_snapshot(self):
        return self.core.causal_snapshot()

    def restore_causal(self, snap):
        return self.core.restore_causal(snap)

    # -- self-inspection -------------------------------------------------
    def graph(self, threshold=0.01, use_do=False):
        """Explicit DAG over a matrix (nodes = features).

        ``use_do=False`` builds it from ``C_obs`` (association);
        ``use_do=True`` builds it from ``C_do`` (directed effects).
        """
        return self.core.build_graph(threshold, use_do=use_do)

    def rung_weights(self):
        """How much each rung currently carries."""
        return {
            "C_obs": float(torch.complex(self.core.C_real, self.core.C_imag).abs().mean()),
            "C_do": float(torch.complex(self.core.C_do_real, self.core.C_do_imag).abs().mean()),
            "C_struct": float(torch.complex(self.core.C_struct_real,
                                            self.core.C_struct_imag).abs().mean()),
        }

    def describe(self):
        g = self.graph(0.01).summary()
        return {
            "neuron": "Elbàlor (ArchD_STDP_Linear)",
            "rungs": [Rungs.ASSOCIATION, Rungs.INTERVENTION, Rungs.COUNTERFACTUAL],
            "activation": "complex metabolic, Phi(r) = normal CDF, Wirtinger backward",
            "gate": "ALS adaptive leaky spiking on |z|",
            "spike_rate": None if self._last_spikes is None else round(float(self._last_spikes), 4),
            "graph": g,
            "rung_weights": {k: round(v, 6) for k, v in self.rung_weights().items()},
        }
