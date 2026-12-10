"""Complex metabolic activation with hand-derived Wirtinger backward."""

import math
import torch


class NecroComplexActivation(torch.autograd.Function):
    """
    Complex activation a = r * Phi(r) * exp(i * (theta + phase_shift)).

    Phi(r) = 1/2 * (1 + erf(r / sqrt(2))) — standard normal CDF.
    Never zero for any r > 0. Signal energy is preserved.
    Only phase is modulated by thermal history.
    """

    @staticmethod
    def forward(ctx, z, phase_shift):
        r = z.abs().clamp(min=1e-6)
        theta = torch.atan2(z.imag, z.real)
        phi_r = 0.5 * (1.0 + torch.erf(r / math.sqrt(2.0)))
        m = r * phi_r
        theta_out = theta + phase_shift
        a_real = m * torch.cos(theta_out)
        a_imag = m * torch.sin(theta_out)
        ctx.save_for_backward(z, r, theta, phi_r, phase_shift, m)
        return torch.complex(a_real, a_imag)

    @staticmethod
    def backward(ctx, grad_output):
        z, r, theta, phi_r, phase_shift, m = ctx.saved_tensors
        go = grad_output

        dm_dr = phi_r + r * (1.0 / math.sqrt(2.0 * math.pi)) * torch.exp(-r ** 2 / 2.0)
        da_dm = torch.exp(1j * (theta + phase_shift))
        da_dtheta = 1j * m * torch.exp(1j * (theta + phase_shift))

        dr_dz = 0.5 * (z.conj() / r)
        dr_dz_conj = 0.5 * (z / r)

        z_safe = torch.where(
            z.abs() < 1e-6,
            torch.complex(torch.full_like(z.real, 1e-6), torch.zeros_like(z.imag)),
            z,
        )
        dtheta_dz = 1.0 / (2.0j * z_safe)
        dtheta_dz_conj = -1.0 / (2.0j * z_safe.conj())

        dy_dz = da_dm * dm_dr * dr_dz + da_dtheta * dtheta_dz
        dy_dzbar = da_dm * dm_dr * dr_dz_conj + da_dtheta * dtheta_dz_conj

        grad_z = go * torch.conj(dy_dz) + torch.conj(go) * dy_dzbar
        return grad_z, None
