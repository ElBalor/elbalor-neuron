"""A host model casting to fp16/bf16 must not destroy the complex core.

These are the failures that stopped the first Jervis full-stack run:

    expected m1 and m2 to have the same dtype, complex<float> != float
    Expected both inputs to be Half, Float or Double tensors but got BFloat16
"""

import warnings

import pytest
import torch

from elbalor import ElbalorNeuron

DTYPES = [torch.float32, torch.float16, torch.bfloat16]


@pytest.mark.parametrize("dtype", DTYPES)
def test_core_stays_complex_after_a_real_dtype_cast(dtype):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        neuron = ElbalorNeuron(32).to(dtype)
    assert neuron.core.weight.is_complex(), f"core flattened by .to({dtype})"
    assert neuron.core.weight.dtype == torch.complex64


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_real_dtype_cast_preserves_the_imaginary_part(dtype):
    """Restoring the dtype is not enough: the values have to survive too.

    The guard this replaces recorded which tensors were complex, let the cast
    flatten them, then only put the dtype back. ``core.weight.imag`` measured
    0.038 before ``.to(bf16)`` and exactly 0.0 after: a complex core silently
    turned real, which no dtype assertion can catch.
    """
    neuron = ElbalorNeuron(32)
    with torch.no_grad():
        neuron.core.weight.imag.normal_(std=0.05)
    before = neuron.core.weight.imag.detach().clone()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        neuron = neuron.to(dtype)
    assert torch.equal(neuron.core.weight.imag.detach(), before), \
        f".to({dtype}) changed the imaginary part of the core weight"
    assert neuron.core.weight.imag.abs().mean() > 0


def test_bf16_cast_keeps_the_state_float32():
    """``torch.complex`` has no bf16 kernel, so the state cannot follow the host."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        neuron = ElbalorNeuron(32).to(torch.bfloat16)
    assert neuron.core.z_fast_real.dtype == torch.float32
    assert neuron.to_complex.weight.dtype == torch.float32
    # And the core must still run in that state.
    y = neuron(torch.randn(2, 3, 32, dtype=torch.bfloat16))
    assert torch.isfinite(y.float()).all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_forward_accepts_the_host_dtype_and_returns_it(dtype):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        neuron = ElbalorNeuron(32).to(dtype)
        x = torch.randn(2, 5, 32, dtype=dtype)
        y = neuron(x)
    assert y.shape == x.shape
    assert y.dtype == dtype, "the neuron must hand back the host's dtype"
    assert torch.isfinite(y.float()).all()


def test_bf16_input_still_trains():
    """Gradients must flow back into the complex core through a bf16 host."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        neuron = ElbalorNeuron(32).to(torch.bfloat16)
        x = torch.randn(2, 3, 32, dtype=torch.bfloat16)
        neuron(x).float().pow(2).mean().backward()
    assert neuron.core.weight.grad is not None
    assert torch.isfinite(neuron.core.weight.grad.abs()).all()
