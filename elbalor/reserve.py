"""The Conservative Complex Gradient Reserve.

ArchD's protection splits an incoming gradient into a permitted part
``G_parallel`` that reaches the weight and a blocked part ``G_blocked`` that
does not. Today the blocked part is reduced to its magnitude and used to move
``phase_mem``:

    G_blocked  ->  ||G_blocked||  ->  dphi

The norm removes the direction, and with it the sign and the complex phase. Two
refusals of equal size pointing opposite ways become the same number.

This module keeps the blocked gradient **as it is**, in the complex field, and
gives it a controlled path back:

    G_t = G_parallel + G_blocked
    R_t <- decay * R_{t-1} + G_blocked          (the reserve, complex, exact)
    G_tilde = G_parallel + alpha * T(R_t)       (validated transport, alpha = release_rate)

Four states, kept separate because they answer four different questions:

===================  ==========================================================
``gradient_reserve`` what was refused, with sign, direction and phase intact
``phase_mem``        the neuron's learned phase response (unchanged)
``thermal_state``    how much may be released at all
``weight``           the frozen base; never written by this module
===================  ==========================================================

The reserve is a new learning subsystem, not a new activation. Nothing here
touches ``NecroComplexActivation``, the thermal mechanism, ``C_obs``,
``C_do``, ``C_struct`` or ``phase_mem``.

One subtlety is load-bearing: the phase summary in :meth:`accumulate` uses the
angle of the aggregate complex signal. That is the right thing to feed
``phase_mem``, and it is **not** a conserved quantity. The reserve is what
retains the signal. Never treat the angle as a stand-in for the gradient.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["ElbalorGradientReserve", "unitary_transport",
           "conservative_transport",
           "project_gradients_orthogonal_with_reserve",
           "project_to_tangent", "inject_reserve_release"]


class ElbalorGradientReserve(nn.Module):
    """Complex gradient reserve for Elbàlor.

    Stores blocked gradients without collapsing them to magnitudes. Release is
    controlled explicitly; conservation depends on the redistribution operator
    and on the optimizer integration.

    Args:
        shape: shape of the parameter the reserve belongs to, e.g.
            ``(out_features, in_features)`` for a complex weight.
        decay: per-step retention factor in ``[0, 1]``. ``1.0`` accumulates
            without loss, so the reserve is the exact running sum.
        release_rate: fraction ``alpha`` handed back per release call.

    Buffers:
        reserve: ``cfloat`` tensor of ``shape`` — the retained gradient.
        phase_memory: ``float32`` tensor of ``shape[-1]`` — a *separate*
            summary, never a replacement for the reserve.
    """

    def __init__(self, shape, decay=0.95, release_rate=0.1):
        super().__init__()
        if not (0.0 <= decay <= 1.0):
            raise ValueError("decay must lie in [0, 1]")
        if not (0.0 <= release_rate <= 1.0):
            raise ValueError("release_rate must lie in [0, 1]")
        self.decay = float(decay)
        self.release_rate = float(release_rate)

        self.register_buffer("reserve", torch.zeros(shape, dtype=torch.cfloat))
        self.register_buffer("phase_memory",
                             torch.zeros(shape[-1], dtype=torch.float32))

    @classmethod
    def from_parameter(cls, param, decay=0.95, release_rate=0.1):
        """A reserve sized and placed for ``param``.

        Use this instead of ``ElbalorGradientReserve(param.shape)``: the plain
        constructor builds its buffers on CPU, and a CUDA training loop will
        fail on the first ``accumulate`` with a device mismatch.
        """
        return cls(param.shape, decay=decay, release_rate=release_rate).to(param.device)

    # -- write ------------------------------------------------------------
    @torch.no_grad()
    def accumulate(self, blocked_gradient):
        """Fold one blocked gradient into the reserve, intact.

        The full complex value is kept — sign, direction and phase. The phase
        summary is updated beside it and cannot modify it.
        """
        blocked = blocked_gradient.detach().to(self.reserve.dtype)
        if blocked.shape != self.reserve.shape:
            raise ValueError(
                f"blocked gradient shape {tuple(blocked.shape)} does not match "
                f"reserve shape {tuple(self.reserve.shape)}")

        self.reserve.mul_(self.decay).add_(blocked)

        # Phase memory is a separate summary, not a replacement for the
        # original gradient.
        if blocked.is_complex():
            feature_signal = blocked.reshape(-1, blocked.shape[-1]).sum(dim=0)
            phase_delta = torch.angle(feature_signal)
            strength = feature_signal.abs()
            active = strength > 1e-8
            self.phase_memory[active] = torch.remainder(
                self.phase_memory[active] + phase_delta[active] + torch.pi,
                2 * torch.pi,
            ) - torch.pi

    # -- read -------------------------------------------------------------
    @torch.no_grad()
    def release(self, transport=None):
        """Return a controlled portion of the reserve.

        ``transport`` must be designed for the conservation invariant you
        actually need. Identity transport is the safe default: it preserves
        every component, so the reserve can be debited exactly.

        With a non-identity transport the reserve is **not** modified here:
        subtracting an amount that was moved elsewhere would break whichever
        invariant the transport was chosen to preserve. Use
        :meth:`release_with_adjoint` when you have a validated adjoint.
        """
        if transport is None:
            transported = self.reserve
        else:
            transported = transport(self.reserve)

        released = self.release_rate * transported

        if transport is None:
            self.reserve.sub_(released)

        return released

    @torch.no_grad()
    def release_with_adjoint(self, transport, debit):
        """Release through a transport, debiting by its validated dual.

        Debits the reserve by ``debit(released)``, so the transfer neither
        creates nor destroys the quantity the transport conserves:

        * unitary ``U`` (conserves ``||R||``): ``debit(x) = U^H x``, giving a
          debit of exactly ``release_rate * R``;
        * column-stochastic ``P`` (conserves ``1^T R``): ``debit(x) = x``,
          which is exact because ``1^T P R = 1^T R``.

        ``release()`` with identity transport is the special case
        ``T = debit = I``.
        """
        transported = transport(self.reserve)
        released = self.release_rate * transported
        self.reserve.sub_(debit(released).to(self.reserve.dtype))
        return released

    # -- diagnostics ------------------------------------------------------
    def norm(self):
        """Frobenius norm of the retained signal."""
        return float(self.reserve.abs().pow(2).sum().sqrt())

    def is_empty(self, atol=0.0):
        return float(self.reserve.abs().max()) <= atol

    def extra_repr(self):
        return (f"shape={tuple(self.reserve.shape)}, decay={self.decay}, "
                f"release_rate={self.release_rate}, |R|={self.norm():.4g}")

    def __repr__(self):
        return f"ElbalorGradientReserve({self.extra_repr()})"


# ----------------------------------------------------------------------
# Transport laws
# ----------------------------------------------------------------------
def unitary_transport(size, seed=None, device=None):
    """A complex unitary ``U`` with ``U^H U = I``, as a callable.

    Redistributes the reserve across features **without** destroying its total
    squared magnitude: ``||U R|| = ||R||``. It redirects the signal; it does not
    generally preserve the componentwise sum.

    Returned object is ``(forward, debit)`` with ``debit = U^H``: apply it as
    ``reserve.release_with_adjoint(*unitary_transport(size))``.
    """
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(int(seed))
    z = torch.randn(size, size, 2, generator=gen, dtype=torch.float64)
    a = torch.complex(z[..., 0], z[..., 1])
    q, r = torch.linalg.qr(a)
    # Fix the phase so the decomposition is unique: Q * diag(sign(diag(R))).
    d = torch.diagonal(r)
    ph = d / d.abs().clamp_min(1e-30)
    q = q * ph.conj()
    u = q.to(device=device, dtype=torch.cfloat)

    # Adapt to whatever device the reserve lives on, rather than guessing at
    # construction time.
    forward = lambda x: u.to(x.device) @ x
    debit = lambda x: u.conj().transpose(-1, -2).to(x.device) @ x
    return forward, debit


def project_to_tangent(x, w, epsilon=1e-6):
    """Remove from ``x`` the part parallel to each row of ``w``.

    This is the same split ArchD's protection performs, applied to the release
    instead of to the incoming gradient. It is what makes a release legal: the
    blocked component was refused because it was parallel to the weight, so the
    reserved signal may only re-enter through the complement. Returns ``x`` with
    ``Re<W_i, x_i> = 0`` for every row ``i``.
    """
    norm = torch.sum(w.abs() ** 2, dim=1, keepdim=True) + epsilon
    coeff = torch.sum((w.conj() * x).real, dim=1, keepdim=True) / norm
    return x - coeff * w


def inject_reserve_release(model, reserves, transport=None, transport_debit=None,
                           epsilon=1e-6):
    """Release reserved learning into the weights through the optimizer.

    Call it **after** ``loss.backward()`` and **before** ``optimizer.step()``::

        loss.backward()
        project_gradients_orthogonal_with_reserve(model, reserve=reserves)
        inject_reserve_release(model, reserves, *unitary_transport(n))
        optimizer.step()

    The released signal is added to ``param.grad``, never written into
    ``param.data``. That is deliberate: momentum, weight decay, gradient
    clipping and any other optimizer state see the release as ordinary
    gradient, so the update is accounted for exactly once and by the optimizer
    that owns it.

    Two invariants are enforced here rather than assumed:

    1. the release is projected onto the legal complement of every weight row,
       so the constraint that blocked it is still satisfied;
    2. the reserve is debited by the dual amount, so a signal is never both
       applied and kept.

    Args:
        model: the module whose parameters are being trained.
        reserves: one :class:`ElbalorGradientReserve`, or ``{name: reserve}``.
        transport: ``None`` for identity, else a transport callable.
        transport_debit: the validated dual of ``transport``. Required when a
            transport is given.
        epsilon: ridge term, identical to the projection's.

    Returns:
        ``{name: injected_allowed_component}`` — what each parameter received.
    """
    if transport is not None and transport_debit is None:
        raise ValueError(
            "a transport must be paired with its validated debit; call "
            "unitary_transport() or conservative_transport() for both")

    injected = {}
    for name, param in model.named_parameters():
        target = reserves.get(name) if isinstance(reserves, dict) else reserves
        if target is None or param.grad is None:
            continue
        if not param.is_complex() or param.dim() < 2:
            continue
        if target.is_empty(atol=1e-12):
            continue
        if target.reserve.shape != param.shape:
            raise ValueError(
                f"reserve for {name} has shape {tuple(target.reserve.shape)} "
                f"but the parameter is {tuple(param.shape)}")

        if transport is None:
            released = target.release()
        else:
            released = target.release_with_adjoint(transport, transport_debit)

        allowed = project_to_tangent(released, param.data, epsilon=epsilon)
        param.grad = param.grad + allowed
        injected[name] = allowed.detach()
    return injected


def project_gradients_orthogonal_with_reserve(model, reserve=None, epsilon=1e-6):
    """The same projection as ArchD's, but the stripped part is preserved.

    ``project_gradients_orthogonal`` computes

        proj_i = <W_i, G_i> / ||W_i||^2 ,    G_i <- G_i - proj_i W_i

    and throws away ``proj_i W_i`` — that is the blocked component. This
    function performs the *identical* gradient assignment (so training behaves
    exactly as before) and additionally captures ``proj_i W_i`` intact, complex
    phase included, into a reserve.

    Args:
        model: any module with complex parameters of dim >= 2.
        reserve: ``None`` (capture only, returned to the caller), a single
            :class:`ElbalorGradientReserve` shared by all parameters, or a
            ``{param_name: ElbalorGradientReserve}`` mapping.
        epsilon: the same ridge term the original uses.

    Returns:
        ``{name: blocked_component}`` for every projected parameter, so the
        blocked signal is available even when no reserve was supplied.
    """
    captured = {}
    for name, param in model.named_parameters():
        if param.grad is not None and param.is_complex() and param.dim() >= 2:
            W = param.data
            G = param.grad.data
            norm = torch.sum(W.abs() ** 2, dim=1, keepdim=True) + epsilon
            proj = torch.sum((W.conj() * G).real, dim=1, keepdim=True) / norm
            blocked = proj * W

            # Identical assignment to the original: only the orthogonal part
            # reaches the optimizer.
            param.grad.data = G - blocked
            captured[name] = blocked.detach()

            if reserve is not None:
                target = reserve.get(name) if isinstance(reserve, dict) else reserve
                if target is not None:
                    target.accumulate(blocked)
    return captured


def conservative_transport(size, seed=None, device=None):
    """A column-stochastic ``P`` with ``1^T P = 1^T``, as a callable.

    Preserves the **sum** of the complex feature signals across connected
    units: every column of ``P`` is non-negative and sums to one, so nothing is
    created or destroyed in aggregate. It does not preserve the norm, and it
    does not preserve each individual direction — it is transport between
    connected units, not a rotation.

    ``P`` is column-stochastic and therefore not invertible, so the debit is the
    identity: since ``1^T P R = 1^T R``, removing exactly the released amount
    keeps the conserved sum intact.

    Returned object is ``(forward, debit)`` with ``debit = I``.
    """
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(int(seed))
    logits = torch.randn(size, size, generator=gen, dtype=torch.float64)
    p = torch.softmax(logits, dim=0)            # columns sum to 1
    p = p.to(device=device, dtype=torch.cfloat)

    forward = lambda x: p.to(x.device) @ x
    # 1^T P = 1^T, so the released amount *is* the conserved amount to remove.
    # P is not invertible; inventing P^T here would break the sum invariant.
    debit = lambda x: x
    return forward, debit
