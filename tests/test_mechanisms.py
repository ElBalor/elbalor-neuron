"""Mechanism-level tests — verify each architecture's internal state actually updates.

Shape tests prove a layer runs; these tests prove the paper's mechanisms hold:

- §4   the hand-derived Wirtinger backward matches real-parameterized autograd
- §3   the permeability mask silences hot neurons (base layer)
- §6.1 blocked gradients accumulate in the phase reserve (A)
- §6.2 blocked gradients write the global memory matrix C (B)
- §6.3 fast/slow traces drive the STDP phase memory (C)
- §6.4 hot neurons are fully frozen (D, p_min = 0)
- §6.3 the p_min = 0.10 plasticity floor keeps hot neurons trainable (C)
- §6.4 graduated defense fortifies attacked neurons (D)
- §5.2 eval is a read-only forward pass for every architecture
"""

import math

import pytest
import torch

from elbalor import (
    NecroComplexActivation,
    NecroComplexLinear,
    PhaseReserveLinear,
    PhaseMemoryLinear,
    PerNeuronSTDPLinear,
    ArchD_STDP_Linear,
)


def _sum_loss(a):
    """Real loss touching every element, so every neuron receives gradient."""
    return a.real.sum() + a.imag.sum()


def test_wirtinger_backward_matches_stock_autograd():
    """§4 invariant: the hand-derived Wirtinger backward must agree with
    stock PyTorch complex autograd through an equivalent graph of real
    primitives. (Verified to machine precision — also against central
    finite differences, see diag_wirtinger.py history.)"""
    torch.manual_seed(0)
    z0 = torch.randn(4, 6, dtype=torch.cdouble)
    z0 = torch.where(z0.abs() < 0.3, z0 + 0.5, z0)  # stay away from origin
    shift = torch.randn(6, dtype=torch.float64) * 0.5
    w_r = torch.randn(4, 6, dtype=torch.float64)
    w_i = torch.randn(4, 6, dtype=torch.float64)

    # Reference: stock autograd through real primitives
    z_ref = z0.clone().requires_grad_()
    r = z_ref.abs()
    theta = torch.atan2(z_ref.imag, z_ref.real)
    phi_r = 0.5 * (1.0 + torch.erf(r / math.sqrt(2.0)))
    m = r * phi_r
    th = theta + shift
    out = torch.complex(m * torch.cos(th), m * torch.sin(th))
    (w_r * out.real + w_i * out.imag).sum().backward()

    # Custom Wirtinger backward
    z = z0.clone().requires_grad_()
    a = NecroComplexActivation.apply(z, shift)
    (w_r * a.real + w_i * a.imag).sum().backward()

    assert torch.allclose(z.grad, z_ref.grad, rtol=1e-10, atol=1e-12), \
        "custom Wirtinger backward disagrees with stock complex autograd"


def test_permeability_mask_silences_hot_neurons():
    """Base layer: thermal_mag = 10 -> p = 1 - tanh(10/0.3) = 0 in fp32.
    Weight rows for hot neurons must receive exactly zero gradient."""
    torch.manual_seed(0)
    layer = NecroComplexLinear(16, 32, num_tasks=2)
    with torch.no_grad():
        layer.thermal_mag[:16].fill_(10.0)  # hot
        layer.thermal_mag[16:].fill_(0.0)   # cold

    x = torch.randn(8, 16, dtype=torch.cfloat)
    loss = _sum_loss(layer(x, 0))
    loss.backward()

    row_norms = layer.weight.grad.abs().sum(dim=1)
    assert row_norms[:16].max().item() < 1e-12, "hot neurons received gradient"
    assert row_norms[16:].min().item() > 0.0, "cold neurons received no gradient"


def test_phase_reserve_accumulates_blocked_gradient():
    """Arch A: with a hot layer, backward must move phase_reserve off zero."""
    torch.manual_seed(0)
    layer = PhaseReserveLinear(16, 32, num_tasks=2)
    with torch.no_grad():
        layer.thermal_mag.fill_(1.0)  # p ~ 0.0025, almost all gradient blocked

    x = torch.randn(8, 16, dtype=torch.cfloat)
    loss = _sum_loss(layer(x, 0))
    loss.backward()
    layer.apply_updates()

    assert layer.phase_reserve.abs().sum().item() > 0.0
    assert layer.phase_reserve.abs().max().item() <= math.pi + 1e-6


def test_phase_memory_matrix_writes_C():
    """Arch B: blocked gradients must write the global memory C."""
    torch.manual_seed(0)
    layer = PhaseMemoryLinear(16, 32, num_tasks=2)
    with torch.no_grad():
        layer.thermal_mag.fill_(1.0)

    x = torch.randn(8, 16, dtype=torch.cfloat)
    loss = _sum_loss(layer(x, 0))
    loss.backward()
    layer.apply_updates()

    assert layer.C_real.abs().sum().item() > 0.0
    assert layer.C_imag.abs().sum().item() > 0.0


def test_stdp_traces_drive_phase_memory():
    """Arch C: one training forward must populate fast/slow traces,
    the smoothed differential, and the phase memory."""
    torch.manual_seed(0)
    layer = PerNeuronSTDPLinear(16, 32, num_tasks=2)
    x = torch.randn(8, 16, dtype=torch.cfloat)

    layer(x, 0)
    layer.apply_updates()

    assert layer.fast_act.abs().sum().item() > 0.0
    assert layer.slow_act.abs().sum().item() > 0.0
    assert layer.delta_smooth.abs().sum().item() > 0.0
    assert layer.phase_mem.abs().sum().item() > 0.0
    assert layer.phase_mem.abs().max().item() <= math.pi + 1e-6


def test_archd_writes_all_memory_buffers():
    """Arch D: forward writes thermal state, traces and C; backward
    writes phase_mem from the blocked gradient."""
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=2)
    x = torch.randn(8, 16, dtype=torch.cfloat)

    layer(x, 0)
    layer.apply_updates()
    assert layer.thermal_mag.abs().sum().item() > 0.0
    assert layer.z_fast_real.abs().sum().item() > 0.0
    assert layer.delta_smooth.abs().sum().item() > 0.0
    assert layer.C_real.abs().sum().item() > 0.0

    loss = _sum_loss(layer(x, 0))
    loss.backward()
    layer.apply_updates()
    assert layer.phase_mem.abs().sum().item() > 0.0
    assert layer.phase_mem.abs().max().item() <= math.pi + 1e-6


def test_archd_fully_freezes_hot_neurons():
    """Arch D, p_min = 0: thermal_mag = 10 -> p = 0 -> zero weight gradient."""
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=2)
    with torch.no_grad():
        layer.thermal_mag.fill_(10.0)

    x = torch.randn(8, 16, dtype=torch.cfloat)
    loss = _sum_loss(layer(x, 0))
    loss.backward()

    assert layer.weight.grad.abs().max().item() < 1e-12, \
        "fully hot neuron received gradient — freeze is broken"
    assert layer.bias.grad.abs().max().item() < 1e-12


def test_archc_plasticity_floor_keeps_hot_neurons_trainable():
    """Arch C, p_min = 0.10: hot neurons keep ~10% of their gradient.
    Not zero (floor), and far below cold neurons (mask active)."""
    torch.manual_seed(0)
    layer = PerNeuronSTDPLinear(16, 32, num_tasks=2)
    with torch.no_grad():
        layer.thermal_mag[:16].fill_(10.0)  # hot -> p = 0.10 exactly
        layer.thermal_mag[16:].fill_(0.0)   # cold -> p = 1.0

    x = torch.randn(8, 16, dtype=torch.cfloat)
    loss = _sum_loss(layer(x, 0))
    loss.backward()

    row_norms = layer.weight.grad.abs().sum(dim=1)
    hot_mean = row_norms[:16].mean().item()
    cold_mean = row_norms[16:].mean().item()
    assert row_norms[:16].min().item() > 0.0, "plasticity floor collapsed to zero"
    assert hot_mean < 0.35 * cold_mean, \
        f"mask not attenuating: hot={hot_mean:.4f} cold={cold_mean:.4f}"


def test_graduated_defense_fortifies_attacked_neurons():
    """Arch D §6.4: a hot neuron under attack (nonzero blocked gradient)
    must be fortified — thermal_mag increases after the backward pass."""
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=2)
    with torch.no_grad():
        layer.thermal_mag.fill_(0.9)

    x = torch.randn(8, 16, dtype=torch.cfloat)
    layer(x, 0)  # forward advances thermal state via the leaky integrator
    thermal_at_backward = layer.thermal_mag.clone()

    loss = _sum_loss(layer(x, 0))
    loss.backward()

    assert layer._pending_mag is not None
    assert (layer._pending_mag > thermal_at_backward).all(), \
        "graduated defense did not fortify a hot, attacked neuron"

    layer.apply_updates()
    assert (layer.thermal_mag > thermal_at_backward).all()


@pytest.mark.parametrize("cls", [
    NecroComplexLinear,
    PhaseReserveLinear,
    PhaseMemoryLinear,
    PerNeuronSTDPLinear,
    ArchD_STDP_Linear,
])
def test_eval_forward_is_read_only(cls):
    """§5.2 invariant: eval must not write to any buffer, for every layer."""
    torch.manual_seed(0)
    layer = cls(16, 32, num_tasks=2)
    x = torch.randn(8, 16, dtype=torch.cfloat)

    layer.train()
    layer(x, 0)
    layer.apply_updates()

    snap = {n: b.clone() for n, b in layer._buffers.items()}

    layer.eval()
    for _ in range(2):
        layer(x, 0)

    for n, b in layer._buffers.items():
        assert torch.allclose(b, snap[n]), \
            f"eval modified buffer '{n}' — the §5.2 invariant is broken"
