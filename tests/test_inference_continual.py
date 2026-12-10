"""Inference-time continual learning tests.

Three invariants:
  1. Base weights never move when inference_learning=True.
  2. Memory writes (C_obs, C_do, thermal state) continue in eval mode.
  3. Autonomy gates modulate psi: bore → 0, overheat → -1, normal → +1.
"""

import torch
import torch.nn.functional as F

from elbalor import ArchD_STDP_Linear


def _cx(b, f): return torch.randn(b, f, dtype=torch.cfloat)


def test_base_weight_frozen_at_inference():
    """With inference_learning=True and model.eval(), base weight must not move."""
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=None,
                              task_bias_mode="emergent",
                              inference_learning=True)
    layer.eval()

    W0 = layer.weight.clone()
    b0 = layer.bias.clone()

    x = _cx(8, 16)
    for _ in range(10):
        layer(x, 0)
        layer.apply_updates()

    assert torch.allclose(layer.weight, W0), "base weight moved at inference"
    assert torch.allclose(layer.bias, b0), "base bias moved at inference"


def test_memory_grows_at_inference():
    """C_obs and C_do must grow during inference when inference_learning=True."""
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=None,
                              task_bias_mode="emergent",
                              inference_learning=True)
    layer.eval()

    C_obs0 = layer.C_real.clone()
    C_do0  = layer.C_do_real.clone()
    T0     = layer.thermal_mag.clone()

    x = _cx(8, 16)
    for _ in range(20):
        layer(x, 0)
        layer.apply_updates()

    assert (layer.C_real - C_obs0).abs().sum() > 0, "C_obs did not grow"
    assert (layer.C_do_real - C_do0).abs().sum() > 0, "C_do did not grow"
    assert (layer.thermal_mag - T0).abs().sum() > 0, "thermal_mag did not move"


def test_eval_is_read_only_when_flag_off():
    """With inference_learning=False, eval stays pure (original invariant)."""
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=3)   # inference_learning=False
    layer.train()
    _ = layer(_cx(8, 16), 0)
    layer.apply_updates()

    snap = {n: b.clone() for n, b in layer._buffers.items()}

    layer.eval()
    for _ in range(5):
        _ = layer(_cx(8, 16), 0)

    for n, b in layer._buffers.items():
        assert torch.allclose(b, snap[n]), f"eval wrote to buffer '{n}'"


def test_autonomy_gate_bored():
    """When activity is below threshold, psi_scale = 0."""
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=None,
                              task_bias_mode="emergent",
                              inference_learning=True,
                              boredom_threshold=0.5)
    with torch.no_grad():
        layer.slow_act.fill_(0.0)
        layer.thermal_mag.fill_(0.1)

    scale = layer._autonomy_gate()
    assert scale == 0.0, f"boring input should give scale=0, got {scale}"


def test_autonomy_gate_overheat():
    """When thermal state exceeds threshold, psi_scale = -1."""
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=None,
                              task_bias_mode="emergent",
                              inference_learning=True,
                              overheat_threshold=0.9)
    with torch.no_grad():
        layer.slow_act.fill_(0.5)
        layer.thermal_mag.fill_(0.99)

    scale = layer._autonomy_gate()
    assert scale == -1.0, f"overheated neuron should give scale=-1, got {scale}"


def test_autonomy_gate_normal():
    """Normal activity and temperature gives scale=+1."""
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=None,
                              task_bias_mode="emergent",
                              inference_learning=True)
    with torch.no_grad():
        layer.slow_act.fill_(0.5)
        layer.thermal_mag.fill_(0.5)

    scale = layer._autonomy_gate()
    assert scale == 1.0, f"normal state should give scale=+1, got {scale}"


def test_anti_hebbian_when_overheated():
    """
    Overheated inference must push psi negative and erode C_obs.

    C_obs is preloaded at 0.005 per entry so its column norms (~0.014)
    sit BELOW the 0.1 freeze threshold. That keeps the update mask open
    so the anti-Hebbian write can act. Larger preloads trigger the
    freeze and C becomes untouchable, which is correct behavior but not
    what this test is checking.
    """
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=None,
                              task_bias_mode="emergent",
                              inference_learning=True,
                              overheat_threshold=0.5)
    layer.eval()

    with torch.no_grad():
        layer.C_real.fill_(0.005)
        layer.slow_act.fill_(0.5)
        layer.thermal_mag.fill_(0.9)   # above overheat_threshold

    C0 = layer.C_real.norm().item()

    x = _cx(8, 16)
    for _ in range(10):
        layer(x, 0)
        layer.apply_updates()

    C1 = layer.C_real.norm().item()
    assert C1 < C0, f"anti-Hebbian did not erode C: {C0:.4f} -> {C1:.4f}"


def test_emergent_mode_no_task_idx():
    """Emergent mode runs without a task_idx."""
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=None,
                              task_bias_mode="emergent")
    layer.train()

    out = layer(_cx(8, 16))
    assert out.shape == (8, 32)

    out2 = layer(_cx(8, 16), 0)
    assert out2.shape == (8, 32)


def test_none_mode_has_no_task_params():
    """task_bias_mode='none' has no task bias parameters at all."""
    layer = ArchD_STDP_Linear(16, 32, num_tasks=None,
                              task_bias_mode="none")
    assert layer.task_biases is None
    assert layer.task_bias is None
    assert layer.num_tasks is None


if __name__ == "__main__":
    import sys, traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed, failed = 0, []
    for t in tests:
        try:
            t(); print(f"  PASS  {t.__name__}"); passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
            failed.append((t.__name__, traceback.format_exc()))
    print(f"\n{passed}/{len(tests)} passed")
    if failed:
        for name, tb in failed:
            print("\n" + "=" * 60); print(name); print("=" * 60); print(tb)
        sys.exit(1)