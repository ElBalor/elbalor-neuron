"""Keep complex state in the dtypes its kernels can actually use.

Three facts force this module to exist:

* ``module.to(dtype=torch.bfloat16)`` casts a ``complex64`` parameter to
  ``bfloat16`` and **silently drops the imaginary part**. The complex core is
  then real, and the next matmul fails with "complex<float> != float".
* Repairing the dtype *after* the cast is not enough: the imaginary values are
  already gone. Measured on ``ElbalorNeuron``: ``core.weight.imag`` has mean
  magnitude 0.040 before ``.to(bf16)`` and exactly 0.0 after. A guard that
  restores ``complex64`` afterwards therefore hands back a real-valued network
  that looks complex. The cast must never reach a complex tensor.
* ``torch.complex`` has no bfloat16 or float16 kernel. A complex module whose
  real companion buffers were cast to bf16 raises
  "Expected both inputs to be Half, Float or Double tensors but got
  BFloat16 and BFloat16" the first time it rebuilds a complex tensor.

So: complex tracks keep their values and their dtype, real companions stay
``float32``, and only the device moves. Bridging to the host dtype happens at
the module's forward edges, never in its state.

``_apply`` is the only hook that sees every cast and every device move, which is
why subclasses use :class:`ComplexStateModule` instead of a per-call cast. Any
code that assigns ``param.data = param.data.to(dtype)`` bypasses all of this —
pass tensors through ``module.to(...)`` instead.
"""

import warnings

import torch
import torch.nn as nn

__all__ = ["ComplexStateModule", "preserve_dtype_tracks"]


def preserve_dtype_tracks(module, super_apply, fn, recurse=True):
    """Run ``super_apply(fn)`` without letting ``fn`` flatten complex tensors.

    Args:
        module: the module whose state is being protected.
        super_apply: the unbound ``super()._apply`` of that module.
        fn: the cast/move function torch passed to ``_apply``.
        recurse: torch's own recursion flag.

    Returns:
        Whatever ``super_apply`` returned.
    """
    # Which tensors are complex has to be recorded *before* the cast: once
    # ``.to(dtype)`` has run, a complex tensor is indistinguishable from a real
    # one and the lost values cannot be recovered.
    complex_p = {n for n, p in module.named_parameters() if p.is_complex()}
    complex_b = {n for n, b in module.named_buffers() if b.is_complex()}

    def safe_fn(t):
        if not t.is_complex():
            return fn(t)
        # Probe the move on a 1-element copy so a flattening cast cannot touch
        # the real tensor. ``fn`` that keeps complex (a device move, ``.cpu()``,
        # ``.detach()``) is used as-is; a dtype cast is answered with the same
        # device and the original values.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                device = fn(t[:0]).device
            except Exception:
                device = t.device
        return t.to(device=device) if device is not None else t

    out = super_apply(safe_fn, recurse)

    # Complex tracks are complex64 (the kernels have no half-precision complex
    # form); their real companions are the float32 the complex arithmetic is
    # written against. Integer trackers follow the host untouched.
    for name, p in module.named_parameters():
        want = torch.cfloat if name in complex_p else torch.float32
        if p.dtype != want:
            p.data = p.data.to(want)
    for name, b in module.named_buffers():
        if not b.is_floating_point() and not b.is_complex():
            continue
        want = torch.cfloat if name in complex_b else torch.float32
        if b.dtype != want:
            b.data = b.data.to(want)
    return out


class ComplexStateModule(nn.Module):
    """``nn.Module`` whose complex state survives ``.to(dtype=...)``.

    Subclass this instead of ``nn.Module`` for any module that holds complex
    tensors or rebuilds them with ``torch.complex``.
    """

    def _apply(self, fn, recurse=True):
        return preserve_dtype_tracks(self, super()._apply, fn, recurse)
