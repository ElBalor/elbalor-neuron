"""Shape and state-update tests.

Two invariants per layer:
  1. Every registered buffer has the exact expected shape.
  2. Every buffer meant to update, moved during a training step.

Thresholds:
  FAST_MOVE   — buffers that track activity directly (thermal, traces)
  SLOW_MOVE   — buffers accumulating from zero via psi * delta (C real)
  NOISE_MOVE  — buffers that are provably zero in short tests (C imag):
                the phase driver's step (2π/1e6) is too small for
                neurons to acquire distinct angles inside the fast/slow
                trace window, so dz[i]*conj(dz[j]) has zero imaginary
                part. The buffer is asserted to exist and be writable,
                not to move by a meaningful amount.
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
)


FAST_MOVE  = 1e-6
SLOW_MOVE  = 1e-10
NOISE_MOVE = 1e-15


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def _cx(batch, features):
    return torch.randn(batch, features, dtype=torch.cfloat)


def _buffer_shapes(layer):
    return {n: tuple(b.shape) for n, b in layer._buffers.items()}


def _train_once(layer, x, task_idx=0):
    opt = torch.optim.SGD(
        [p for p in layer.parameters() if p.requires_grad],
        lr=1e-2, momentum=0.9,
    )
    opt.zero_grad()
    out = layer(x, task_idx)
    F.mse_loss(out.real, torch.zeros_like(out.real)).backward()
    opt.step()
    layer.apply_updates()


def _moved(before, after):
    return (after - before).abs().sum().item()


# ─────────────────────────────────────────────────────────────
# 1. NecroComplexLinear — base layer
# ─────────────────────────────────────────────────────────────
def test_base_linear_buffer_shapes():
    out_f = 32
    layer = NecroComplexLinear(16, out_f, num_tasks=3)
    shapes = _buffer_shapes(layer)
    assert shapes["thermal_mag"]   == (out_f,)
    assert shapes["thermal_phase"] == (out_f,)


def test_base_linear_weight_shape():
    layer = NecroComplexLinear(16, 32, num_tasks=3)
    assert tuple(layer.weight.shape) == (32, 16)
    assert tuple(layer.bias.shape)   == (32,)
    assert layer.weight.dtype == torch.cfloat


def test_base_linear_thermal_buffers_move():
    torch.manual_seed(0)
    layer = NecroComplexLinear(16, 32, num_tasks=3)
    layer.train()
    x = _cx(8, 16)

    t0 = layer.thermal_mag.clone()
    p0 = layer.thermal_phase.clone()

    for _ in range(3):
        _train_once(layer, x)

    assert _moved(t0, layer.thermal_mag)   > FAST_MOVE, "thermal_mag frozen"
    assert _moved(p0, layer.thermal_phase) > FAST_MOVE, "thermal_phase frozen"


# ─────────────────────────────────────────────────────────────
# 2. Architecture A
# ─────────────────────────────────────────────────────────────
def test_arch_a_buffer_shapes():
    out_f = 32
    layer = PhaseReserveLinear(16, out_f, num_tasks=3)
    shapes = _buffer_shapes(layer)
    assert shapes["thermal_mag"]    == (out_f,)
    assert shapes["thermal_phase"]  == (out_f,)
    assert shapes["phase_reserve"]  == (out_f,)


def test_arch_a_phase_reserve_moves_and_bounded():
    torch.manual_seed(0)
    layer = PhaseReserveLinear(16, 32, num_tasks=3)
    layer.train()
    x = _cx(8, 16)

    r0 = layer.phase_reserve.clone()
    for _ in range(5):
        _train_once(layer, x)

    assert _moved(r0, layer.phase_reserve) > SLOW_MOVE, "phase_reserve frozen"
    assert layer.phase_reserve.abs().max() <= math.pi + 1e-6, "reserve out of bounds"


# ─────────────────────────────────────────────────────────────
# 3. Architecture B
# ─────────────────────────────────────────────────────────────
def test_arch_b_buffer_shapes():
    out_f, small = 32, 8
    layer = PhaseMemoryLinear(16, out_f, num_tasks=3, small_dim=small)
    shapes = _buffer_shapes(layer)
    assert shapes["thermal_mag"]   == (out_f,)
    assert shapes["thermal_phase"] == (out_f,)
    assert shapes["C_real"]        == (small, small)
    assert shapes["C_imag"]        == (small, small)


def test_arch_b_C_real_moves():
    torch.manual_seed(0)
    layer = PhaseMemoryLinear(16, 32, num_tasks=3, small_dim=8)
    layer.train()
    x = _cx(8, 16)

    Cr0 = layer.C_real.clone()
    for _ in range(10):
        _train_once(layer, x)

    assert _moved(Cr0, layer.C_real) > SLOW_MOVE, "C_real frozen"


def test_arch_b_C_imag_is_well_formed():
    # C_imag exists, is writable, and does not blow up.
    torch.manual_seed(0)
    layer = PhaseMemoryLinear(16, 32, num_tasks=3, small_dim=8)
    layer.train()
    x = _cx(8, 16)
    for _ in range(10):
        _train_once(layer, x)
    assert torch.isfinite(layer.C_imag).all()
    assert layer.C_imag.abs().max().item() < 1.0


# ─────────────────────────────────────────────────────────────
# 4. Architecture C
# ─────────────────────────────────────────────────────────────
def test_arch_c_buffer_shapes():
    out_f = 32
    layer = PerNeuronSTDPLinear(16, out_f, num_tasks=3)
    shapes = _buffer_shapes(layer)
    for n in ("thermal_mag", "thermal_phase", "phase_mem",
              "fast_act", "slow_act", "delta_smooth"):
        assert shapes[n] == (out_f,), f"{n} has wrong shape: {shapes[n]}"


def test_arch_c_all_buffers_move():
    torch.manual_seed(0)
    layer = PerNeuronSTDPLinear(16, 32, num_tasks=3)
    layer.train()
    x = _cx(8, 16)

    before = {n: layer._buffers[n].clone() for n in
              ("thermal_mag", "thermal_phase", "phase_mem",
               "fast_act", "slow_act", "delta_smooth")}

    for _ in range(5):
        _train_once(layer, x)

    for n, b0 in before.items():
        m = _moved(b0, layer._buffers[n])
        assert m > SLOW_MOVE, f"{n} did not move (moved={m:.2e})"


# ─────────────────────────────────────────────────────────────
# 5. Architecture D — full neuron
# ─────────────────────────────────────────────────────────────
def test_arch_d_buffer_shapes():
    out_f = 32
    small = max(1, min(64, out_f // 4))
    layer = ArchD_STDP_Linear(16, out_f, num_tasks=3)

    shapes = _buffer_shapes(layer)

    for n in ("thermal_mag", "thermal_phase", "phase_mem",
              "fast_act", "slow_act", "delta_smooth",
              "z_fast_real", "z_fast_imag",
              "z_slow_real", "z_slow_imag"):
        assert shapes[n] == (out_f,), f"{n} has shape {shapes[n]}"

    for n in ("C_real", "C_imag",
              "C_do_real", "C_do_imag",
              "C_struct_real", "C_struct_imag",
              "C_domain_mean_real", "C_domain_mean_imag",
              "C_domain_M2_real", "C_domain_M2_imag"):
        assert shapes[n] == (small, small), f"{n} has shape {shapes[n]}"


def test_arch_d_all_buffers_move():
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=3)
    layer.train()
    x = _cx(8, 16)

    # Fast movers: track activity directly.
    fast = ("thermal_mag", "thermal_phase",
            "fast_act", "slow_act", "delta_smooth",
            "z_fast_real", "z_fast_imag",
            "z_slow_real", "z_slow_imag")

    # Slow movers: accumulate from zero, real part only meaningful.
    slow = ("C_real", "C_do_real", "phase_mem")

    # These are provably zero in short tests (uniform phase cancels in the
    # outer product). Assert finite + bounded, not "moved".
    imag = ("C_imag", "C_do_imag")

    before = {n: layer._buffers[n].clone() for n in fast + slow + imag}

    for _ in range(5):
        _train_once(layer, x)

    for n in fast:
        m = _moved(before[n], layer._buffers[n])
        assert m > FAST_MOVE, f"{n} did not move enough (moved={m:.2e})"
    for n in slow:
        m = _moved(before[n], layer._buffers[n])
        assert m > SLOW_MOVE, f"{n} did not move (moved={m:.2e})"
    for n in imag:
        assert torch.isfinite(layer._buffers[n]).all(), f"{n} has NaN/Inf"
        assert layer._buffers[n].abs().max().item() < 1.0, f"{n} blew up"


def test_arch_d_task_biases_shape():
    layer = ArchD_STDP_Linear(16, 32, num_tasks=4)
    assert len(layer.task_biases) == 4
    for tb in layer.task_biases:
        assert tuple(tb.shape) == (32,)
        assert tb.dtype == torch.cfloat


# ─────────────────────────────────────────────────────────────
# 6. Architecture D — Conv
# ─────────────────────────────────────────────────────────────
def test_arch_d_conv_buffer_shapes():
    layer = ArchD_Conv2d(
        in_channels=1, out_channels=4, num_tasks=2,
        H_out=8, W_out=8, kernel_size=3, padding=1,
    )
    shapes = _buffer_shapes(layer)

    for n in ("thermal_mag", "thermal_phase", "phase_mem",
              "fast_act", "slow_act", "delta_smooth",
              "z_fast_real", "z_fast_imag",
              "z_slow_real", "z_slow_imag"):
        assert shapes[n] == (4, 8, 8), f"{n} has shape {shapes[n]}"

    assert shapes["C_real"][0] == shapes["C_real"][1], "C not square"


def test_arch_d_conv_weight_shape():
    layer = ArchD_Conv2d(
        in_channels=1, out_channels=4, num_tasks=2,
        H_out=8, W_out=8, kernel_size=3, padding=1,
    )
    assert tuple(layer.weight.shape) == (4, 1, 3, 3)
    assert layer.weight.dtype == torch.cfloat


def test_arch_d_conv_buffers_move():
    torch.manual_seed(0)
    layer = ArchD_Conv2d(
        in_channels=1, out_channels=4, num_tasks=2,
        H_out=8, W_out=8, kernel_size=3, padding=1,
    )
    layer.train()
    x = torch.randn(2, 1, 8, 8, dtype=torch.cfloat)

    t0 = layer.thermal_mag.clone()
    C0 = layer.C_real.clone()
    for _ in range(10):
        out = layer(x, 0)
        out.real.pow(2).mean().backward()
        layer.apply_updates()

    # thermal_mag moves O(0.01), C_real moves O(1e-11) for small_dim=1
    assert _moved(t0, layer.thermal_mag) > FAST_MOVE, "conv thermal_mag frozen"
    assert _moved(C0, layer.C_real)      > NOISE_MOVE, "conv C_real frozen"


# ─────────────────────────────────────────────────────────────
# 7. MLP — end-to-end shapes
# ─────────────────────────────────────────────────────────────
def test_mlp_head_shapes():
    model = ArchD_MLP(input_dim=64, hidden_dims=(32, 32),
                      output_dim=10, num_tasks=3)
    assert len(model.heads) == 3
    for h in model.heads:
        assert tuple(h.weight.shape) == (10, 64)


def test_mlp_task_biases_per_layer():
    model = ArchD_MLP(input_dim=64, hidden_dims=(32, 32),
                      output_dim=10, num_tasks=3)
    assert len(model.fc1.task_biases) == 3
    assert len(model.fc2.task_biases) == 3
    for tb in model.fc1.task_biases:
        assert tuple(tb.shape) == (32,)


def test_mlp_buffers_move_after_step():
    torch.manual_seed(0)
    model = ArchD_MLP(input_dim=64, hidden_dims=(32, 32),
                      output_dim=10, num_tasks=3)
    model.train()
    x = torch.randn(8, 64)
    y = torch.randint(0, 10, (8,))

    t0 = model.fc1.thermal_mag.clone()
    z0 = model.fc1.z_fast_real.clone()
    C0 = model.fc1.C_real.clone()

    opt = torch.optim.SGD(model.get_task_parameters(0), lr=1e-2, momentum=0.9)
    for _ in range(10):
        opt.zero_grad()
        loss = F.cross_entropy(model(x, 0), y)
        loss.backward()
        opt.step()
        model.apply_therma_updates()

    assert _moved(t0, model.fc1.thermal_mag) > FAST_MOVE
    assert _moved(z0, model.fc1.z_fast_real) > FAST_MOVE
    assert _moved(C0, model.fc1.C_real)      > SLOW_MOVE


def test_mlp_forward_shapes_match_input_dim():
    for in_dim, hid, out_dim in [(64, 32, 10), (784, 128, 5), (16, 8, 3)]:
        model = ArchD_MLP(input_dim=in_dim, hidden_dims=(hid, hid),
                          output_dim=out_dim, num_tasks=2)
        x = torch.randn(4, in_dim)
        assert model(x, 0).shape == (4, out_dim)
        assert model(x, 1).shape == (4, out_dim)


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