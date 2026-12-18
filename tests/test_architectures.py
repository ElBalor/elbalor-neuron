"""Architecture tests — verify each layer's mechanism actually fires.

Every test isolates one invariant so a failure points at a specific file.
Run with `pytest -v` or `python test_architectures.py`.
"""

import math
import torch
import torch.nn.functional as F

from elbalor import (
    NecroComplexActivation,
    NecroComplexLinear,
    PhaseReserveLinear,
    PhaseMemoryLinear,
    PerNeuronSTDPLinear,
    ArchD_STDP_Linear,
    ArchD_Conv2d,
    ArchD_MLP,
    project_gradients_orthogonal,
)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def _cx(batch, features):
    return torch.randn(batch, features, dtype=torch.cfloat)


def _train_step(layer, x, task_idx=0, opt=None):
    """One forward + backward + apply_updates."""
    if opt is None:
        opt = torch.optim.SGD(layer.parameters(), lr=1e-2, momentum=0.9)
    opt.zero_grad()
    out = layer(x, task_idx)
    loss = out.abs().pow(2).mean()
    loss.backward()
    opt.step()
    layer.apply_updates()
    return out, loss


# ─────────────────────────────────────────────────────────────
# 1. Activation
# ─────────────────────────────────────────────────────────────
def test_activation_forward_shape():
    z = _cx(4, 8)
    phase = torch.zeros(8)
    a = NecroComplexActivation.apply(z, phase)
    assert a.shape == z.shape
    assert a.dtype == torch.cfloat


def test_activation_magnitude_never_zero():
    # Even for a tiny |z|, magnitude is r * Phi(r) > 0.
    z = torch.full((1, 4), 1e-4, dtype=torch.cfloat)
    phase = torch.zeros(4)
    a = NecroComplexActivation.apply(z, phase)
    assert (a.abs() > 0).all()


def test_activation_phase_shift():
    # Pure real input, phase = pi/2 → output should be purely imaginary.
    z = torch.tensor([[1.0, 2.0]], dtype=torch.cfloat)
    phase = torch.full((2,), math.pi / 2)
    a = NecroComplexActivation.apply(z, phase)
    assert torch.allclose(a.real, torch.zeros_like(a.real), atol=1e-5)
    assert (a.imag.abs() > 0).all()


def test_activation_backward_no_nan():
    z = _cx(4, 8).requires_grad_(True)
    phase = torch.randn(8).requires_grad_(False)
    a = NecroComplexActivation.apply(z, phase)
    loss = a.abs().pow(2).sum()
    loss.backward()
    assert z.grad is not None
    assert not torch.isnan(z.grad.real).any()
    assert not torch.isnan(z.grad.imag).any()


def test_activation_gradient_at_zero_is_safe():
    # z = 0 is the singularity; the code uses z_safe and clamp(min=1e-6).
    z = torch.zeros(1, 4, dtype=torch.cfloat, requires_grad=True)
    phase = torch.zeros(4)
    a = NecroComplexActivation.apply(z, phase)
    a.abs().sum().backward()
    assert not torch.isnan(z.grad.real).any()
    assert not torch.isnan(z.grad.imag).any()


# ─────────────────────────────────────────────────────────────
# 2. Base NecroComplexLinear
# ─────────────────────────────────────────────────────────────
def test_base_linear_forward_shape():
    layer = NecroComplexLinear(16, 8, num_tasks=2)
    layer.train()
    out = layer(_cx(4, 16), 0)
    assert out.shape == (4, 8)


def test_base_linear_thermal_updates():
    layer = NecroComplexLinear(16, 8, num_tasks=2)
    layer.train()
    t0 = layer.thermal_mag.clone()
    for _ in range(5):
        _train_step(layer, _cx(4, 16))
    assert (layer.thermal_mag - t0).abs().sum() > 0


def test_base_linear_thermal_phase_updates():
    layer = NecroComplexLinear(16, 8, num_tasks=2)
    layer.train()
    p0 = layer.thermal_phase.clone()
    for _ in range(5):
        _train_step(layer, _cx(4, 16))
    assert (layer.thermal_phase - p0).abs().sum() > 0


# ─────────────────────────────────────────────────────────────
# 3. Architecture A — Phase Reserve
# ─────────────────────────────────────────────────────────────
def test_arch_a_phase_reserve_moves():
    layer = PhaseReserveLinear(16, 8, num_tasks=2)
    layer.train()
    r0 = layer.phase_reserve.clone()
    for _ in range(10):
        _train_step(layer, _cx(4, 16))
    assert (layer.phase_reserve - r0).abs().sum() > 0


def test_arch_a_phase_reserve_bounded():
    # reserve is tanh(...) * pi, so it must stay in [-pi, pi].
    layer = PhaseReserveLinear(16, 8, num_tasks=2)
    layer.train()
    for _ in range(50):
        _train_step(layer, _cx(4, 16))
    assert layer.phase_reserve.abs().max().item() <= math.pi + 1e-5


# ─────────────────────────────────────────────────────────────
# 4. Architecture B — Phase Memory Matrix
# ─────────────────────────────────────────────────────────────
def test_arch_b_C_updates():
    layer = PhaseMemoryLinear(16, 8, num_tasks=2, small_dim=4)
    layer.train()
    C0 = layer.C_real.clone()
    for _ in range(10):
        _train_step(layer, _cx(4, 16))
    assert (layer.C_real - C0).abs().sum() > 0


def test_arch_b_C_norm_capped():
    layer = PhaseMemoryLinear(16, 8, num_tasks=2, small_dim=4)
    layer.train()
    for _ in range(100):
        _train_step(layer, _cx(4, 16))
    C = torch.complex(layer.C_real, layer.C_imag)
    assert C.norm().item() <= 1.0 + 1e-4


# ─────────────────────────────────────────────────────────────
# 5. Architecture C — Per-Neuron STDP
# ─────────────────────────────────────────────────────────────
def test_arch_c_phase_mem_updates():
    layer = PerNeuronSTDPLinear(16, 8, num_tasks=2)
    layer.train()
    pm0 = layer.phase_mem.clone()
    for _ in range(10):
        _train_step(layer, _cx(4, 16))
    assert (layer.phase_mem - pm0).abs().sum() > 0


def test_arch_c_traces_update():
    layer = PerNeuronSTDPLinear(16, 8, num_tasks=2)
    layer.train()
    f0, s0 = layer.fast_act.clone(), layer.slow_act.clone()
    for _ in range(10):
        _train_step(layer, _cx(4, 16))
    assert (layer.fast_act - f0).abs().sum() > 0
    assert (layer.slow_act - s0).abs().sum() > 0


def test_arch_c_phase_mem_bounded():
    layer = PerNeuronSTDPLinear(16, 8, num_tasks=2)
    layer.train()
    for _ in range(50):
        _train_step(layer, _cx(4, 16))
    assert layer.phase_mem.abs().max().item() <= math.pi + 1e-5


# ─────────────────────────────────────────────────────────────
# 6. Architecture D — full neuron
# ─────────────────────────────────────────────────────────────
def test_arch_d_forward_shape():
    layer = ArchD_STDP_Linear(16, 8, num_tasks=2)
    layer.train()
    out = layer(_cx(4, 16), 0)
    assert out.shape == (4, 8)


def test_arch_d_all_buffers_move():
    layer = ArchD_STDP_Linear(16, 8, num_tasks=2)
    layer.train()
    snap_before = {
        "thermal_mag": layer.thermal_mag.clone(),
        "thermal_phase": layer.thermal_phase.clone(),
        "phase_mem": layer.phase_mem.clone(),
        "z_fast_real": layer.z_fast_real.clone(),
        "z_slow_real": layer.z_slow_real.clone(),
    }
    for _ in range(10):
        _train_step(layer, _cx(4, 16))
    for name, before in snap_before.items():
        after = getattr(layer, name)
        assert (after - before).abs().sum() > 0, f"{name} did not move"


def test_arch_d_obs_matrix_writes():
    layer = ArchD_STDP_Linear(16, 8, num_tasks=2)
    layer.train()
    C0 = layer.C_real.clone()
    for _ in range(10):
        _train_step(layer, _cx(4, 16))
    assert (layer.C_real - C0).abs().sum() > 0


def test_arch_d_do_matrix_writes():
    layer = ArchD_STDP_Linear(16, 8, num_tasks=2, do_self_intervention=True)
    layer.train()
    C_do0 = layer.C_do_real.clone()
    for _ in range(10):
        _train_step(layer, _cx(4, 16))
    assert (layer.C_do_real - C_do0).abs().sum() > 0


def test_arch_d_do_disabled():
    layer = ArchD_STDP_Linear(16, 8, num_tasks=2, do_self_intervention=False,
                              auto_counterfactual=False)
    layer.train()
    for _ in range(10):
        _train_step(layer, _cx(4, 16))
    # C_do stays exactly zero when both interventional paths are off.
    assert layer.C_do_real.abs().sum() == 0


def test_arch_d_phase_mem_wrapped():
    # torch.remainder wrap must keep phase_mem in [-pi, pi] after many steps.
    layer = ArchD_STDP_Linear(16, 8, num_tasks=2)
    layer.train()
    for _ in range(100):
        _train_step(layer, _cx(4, 16))
    assert layer.phase_mem.abs().max().item() <= math.pi + 1e-5


def test_arch_d_C_capped():
    layer = ArchD_STDP_Linear(16, 8, num_tasks=2)
    layer.train()
    for _ in range(100):
        _train_step(layer, _cx(4, 16))
    C = torch.complex(layer.C_real, layer.C_imag)
    assert C.norm().item() <= layer.C_cap + 1e-4


def test_arch_d_commit_domain_needs_two():
    layer = ArchD_STDP_Linear(16, 8, num_tasks=2, auto_commit_domain=False)
    layer.train()
    for _ in range(10):
        _train_step(layer, _cx(4, 16))

    # First commit: no variance yet.
    layer.commit_domain()
    assert layer.C_struct_real.abs().sum() == 0

    # Second commit: variance exists, C_struct should populate.
    layer.commit_domain()
    assert layer.C_struct_real.abs().sum() > 0


def test_arch_d_do_query_runs():
    layer = ArchD_STDP_Linear(16, 8, num_tasks=2)
    layer.train()
    for _ in range(10):
        _train_step(layer, _cx(4, 16))

    activation = torch.randn(4, 8)
    effect = layer.do_query(activation, intervention_idx=[0, 1])
    assert effect.shape == (4, 8)
    assert not torch.isnan(effect).any()


# ─────────────────────────────────────────────────────────────
# 7. Architecture D — Conv
# ─────────────────────────────────────────────────────────────
def test_arch_d_conv_spatial_buffers():
    layer = ArchD_Conv2d(
        in_channels=1, out_channels=4, num_tasks=2,
        H_out=8, W_out=8, kernel_size=3, padding=1,
    )
    layer.train()
    t0 = layer.thermal_mag.clone()
    for _ in range(5):
        x = torch.randn(2, 1, 8, 8, dtype=torch.cfloat)
        out = layer(x, 0)
        out.abs().pow(2).mean().backward()
        layer.apply_updates()
    # thermal_mag is [C_out, H, W] and should have moved per position.
    assert layer.thermal_mag.shape == (4, 8, 8)
    assert (layer.thermal_mag - t0).abs().sum() > 0


def test_arch_d_conv_forward_shape():
    layer = ArchD_Conv2d(
        in_channels=1, out_channels=4, num_tasks=2,
        H_out=8, W_out=8, kernel_size=3, padding=1,
    )
    layer.train()
    x = torch.randn(2, 1, 8, 8, dtype=torch.cfloat)
    out = layer(x, 0)
    assert out.shape == (2, 4, 8, 8)


# ─────────────────────────────────────────────────────────────
# 8. Orthogonal projection
# ─────────────────────────────────────────────────────────────
def test_orthogonal_projection_removes_along_weight_component():
    layer = NecroComplexLinear(8, 4, num_tasks=2)
    layer.train()
    x = _cx(4, 8)
    out = layer(x, 0)
    loss = out.abs().pow(2).mean()
    loss.backward()

    W = layer.weight.data
    G_before = layer.weight.grad.data.clone()

    # The along-weight component before projection is nonzero.
    along_before = (W.conj() * G_before).real.sum(dim=1)
    assert along_before.abs().sum() > 0

    project_gradients_orthogonal(layer)

    G_after = layer.weight.grad.data
    along_after = (W.conj() * G_after).real.sum(dim=1)
    assert along_after.abs().sum() < 1e-5


def test_orthogonal_projection_only_affects_2d_complex():
    layer = NecroComplexLinear(8, 4, num_tasks=2)
    layer.train()
    out = layer(_cx(4, 8), 0)
    out.abs().pow(2).mean().backward()

    # Bias is 1D complex — must be untouched.
    bias_grad_before = layer.bias.grad.data.clone()
    project_gradients_orthogonal(layer)
    assert torch.allclose(layer.bias.grad.data, bias_grad_before)


# ─────────────────────────────────────────────────────────────
# 9. Full MLP integration
# ─────────────────────────────────────────────────────────────
def test_mlp_forward_two_tasks():
    model = ArchD_MLP(input_dim=64, hidden_dims=(32, 32),
                      output_dim=10, num_tasks=2)
    model.train()
    x = torch.randn(4, 64)
    out0 = model(x, 0)
    out1 = model(x, 1)
    assert out0.shape == (4, 10)
    assert out1.shape == (4, 10)


def test_mlp_per_task_optimizer_isolation():
    model = ArchD_MLP(input_dim=64, hidden_dims=(32, 32),
                      output_dim=10, num_tasks=2)

    params0 = set(id(p) for p in model.get_task_parameters(0))
    params1 = set(id(p) for p in model.get_task_parameters(1))

    # Shared weight/bias appear in both.
    assert id(model.fc1.weight) in params0
    assert id(model.fc1.weight) in params1

    # Task-specific params must not be shared.
    assert id(model.fc1.task_biases[0]) not in params1
    assert id(model.fc1.task_biases[1]) not in params0
    assert id(model.heads[0].weight) not in params1
    assert id(model.heads[1].weight) not in params0


def test_mlp_snapshot_roundtrip_identical():
    model = ArchD_MLP(input_dim=64, hidden_dims=(32, 32),
                      output_dim=10, num_tasks=2)
    model.train()
    _ = model(torch.randn(4, 64), 0)
    model.apply_therma_updates()

    snap = model.snapshot()

    # Mutate every buffer via the module accessor.
    with torch.no_grad():
        model.fc1.thermal_mag.fill_(0.9)
        model.fc2.thermal_phase.fill_(0.7)
        model.fc1.phase_mem.fill_(-0.5)

    model.restore(snap)

    assert torch.allclose(model.fc1.thermal_mag, snap["fc1"]["thermal_mag"])
    assert torch.allclose(model.fc2.thermal_phase, snap["fc2"]["thermal_phase"])
    assert torch.allclose(model.fc1.phase_mem, snap["fc1"]["phase_mem"])


def test_mlp_eval_does_not_write_buffers():
    model = ArchD_MLP(input_dim=64, hidden_dims=(32, 32),
                      output_dim=10, num_tasks=2)
    model.train()
    _ = model(torch.randn(4, 64), 0)
    model.apply_therma_updates()

    snap = model.snapshot()

    model.eval()
    with torch.no_grad():
        _ = model(torch.randn(4, 64), 0)

    for name in snap["fc1"]:
        assert torch.allclose(
            model.fc1._buffers[name], snap["fc1"][name]
        ), f"eval wrote to fc1.{name}"


# ─────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed, failed = 0, []
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
            failed.append((t.__name__, traceback.format_exc()))
    print(f"\n{passed}/{len(tests)} passed")
    if failed:
        for name, tb in failed:
            print("\n" + "=" * 60)
            print(name)
            print("=" * 60)
            print(tb)
        sys.exit(1)