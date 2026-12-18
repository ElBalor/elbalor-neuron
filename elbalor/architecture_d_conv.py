"""
Architecture D-CNN — Elbalor's graduated defense, spatially resolved.

Thermal state, phase memory, and STDP traces are per-(channel, position)
instead of per-channel. This matches the MLP case, where each neuron has
its own thermal state and the head depends on that neuron's exact value.
For conv, each (channel, position) is the analog of a neuron.

Core law: Heat does not kill the signal. It redirects it.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .activation import NecroComplexActivation


class ArchD_Conv2d(nn.Module):
    def __init__(self, in_channels, out_channels, num_tasks,
                 H_out, W_out,
                 kernel_size=3, stride=1, padding=1,
                 stiffness=10.0, decay=0.999, tau_freeze=0.3,
                 phi_phase=0.999, p_min=0.0,
                 lr_attack=0.1, attack_threshold=1e-3, defensive_boost=0.01,
                 psi_C=0.005, phi_C=0.99, C_cap=0.5,
                 T_low=0.2, T_high=0.7, tau=0.05):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.H_out = H_out
        self.W_out = W_out
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size, kernel_size,
                        dtype=torch.cfloat)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels, dtype=torch.cfloat))
        fan_in = in_channels * kernel_size * kernel_size
        gain = math.sqrt(2.0 / fan_in)
        nn.init.uniform_(self.weight.real, -gain, gain)
        nn.init.zeros_(self.weight.imag)

        # Per-(channel, position) thermal state
        sp = (out_channels, H_out, W_out)
        self.register_buffer("thermal_mag", torch.zeros(sp))
        self.register_buffer("thermal_phase", torch.zeros(sp))
        self.register_buffer("phase_mem", torch.zeros(sp))
        self.register_buffer("fast_act", torch.zeros(sp))
        self.register_buffer("slow_act", torch.zeros(sp))
        self.register_buffer("delta_smooth", torch.zeros(sp))
        self.register_buffer("z_fast_real", torch.zeros(sp))
        self.register_buffer("z_fast_imag", torch.zeros(sp))
        self.register_buffer("z_slow_real", torch.zeros(sp))
        self.register_buffer("z_slow_imag", torch.zeros(sp))

        # C matrix over channel dims (spatial mean for the STDP path)
        self.small_dim = max(1, min(64, out_channels // 4))
        self.register_buffer("C_real", torch.zeros(self.small_dim, self.small_dim))
        self.register_buffer("C_imag", torch.zeros(self.small_dim, self.small_dim))
        self.C_proj_in = nn.Linear(out_channels, self.small_dim, bias=False)
        self.C_proj_out = nn.Linear(self.small_dim, out_channels, bias=False)
        nn.init.xavier_uniform_(self.C_proj_in.weight, gain=0.1)
        nn.init.zeros_(self.C_proj_out.weight)

        self.register_buffer("time_counter", torch.tensor(0.0))

        self.task_biases = nn.ParameterList([
            nn.Parameter(torch.zeros(out_channels, dtype=torch.cfloat))
            for _ in range(num_tasks)
        ])
        for t in range(num_tasks):
            nn.init.xavier_uniform_(
                self.task_biases[t].real.unsqueeze(0), gain=0.1
            )

        self.stiffness = stiffness
        self.decay = decay
        self.tau_freeze = tau_freeze
        self.phi_phase = phi_phase
        self.p_min = p_min
        self.lr_attack = lr_attack
        self.attack_threshold = attack_threshold
        self.defensive_boost = defensive_boost
        self.psi_C = psi_C
        self.phi_C = phi_C
        self.C_cap = C_cap
        self.T_low, self.T_high, self.tau = T_low, T_high, tau

        self._pending_phase_mem = None
        self._pending_mag = None

    def snapshot(self):
        return {n: b.clone() for n, b in self._buffers.items()}

    def restore(self, snap):
        with torch.no_grad():
            for n, v in snap.items():
                self._buffers[n].copy_(v)

    def forward(self, x, task_idx):
        B, C_in, H, W = x.shape
        Wr = self.weight.real
        Wi = self.weight.imag
        xr, xi = x.real, x.imag
        zr = F.conv2d(xr, Wr, None, self.stride, self.padding) \
             - F.conv2d(xi, Wi, None, self.stride, self.padding)
        zi = F.conv2d(xr, Wi, None, self.stride, self.padding) \
             + F.conv2d(xi, Wr, None, self.stride, self.padding)
        z = torch.complex(zr, zi) \
            + self.bias[None, :, None, None] \
            + self.task_biases[task_idx][None, :, None, None]

        # p is now [C_out, H_out, W_out]
        p_raw = 1.0 - torch.tanh(self.thermal_mag / self.tau_freeze)
        p = torch.clamp(p_raw, min=self.p_min, max=1.0)

        # Phase total broadcast over batch: [C_out, H_out, W_out] → [1, C, H, W]
        frozen_mask = 1.0 - p
        phase_total = self.thermal_phase + frozen_mask * self.phase_mem

        a = NecroComplexActivation.apply(z, phase_total)

        if self.training:
            with torch.no_grad():
                self.time_counter += 1.0
                t = self.time_counter.item()
                ph = 2.0 * math.pi * t / 1_000_000.0

                # Per-position activity: mean over batch only
                act = a.detach().abs().mean(dim=0)          # [C_out, H_out, W_out]
                current = torch.complex(
                    act * math.cos(ph), act * math.sin(ph)
                )

                z_fast = torch.complex(self.z_fast_real, self.z_fast_imag)
                z_slow = torch.complex(self.z_slow_real, self.z_slow_imag)
                z_fast = 0.9 * z_fast + 0.1 * current
                z_slow = 0.95 * z_slow + 0.05 * current
                delta_z = z_fast - z_slow

                self.z_fast_real.copy_(z_fast.real)
                self.z_fast_imag.copy_(z_fast.imag)
                self.z_slow_real.copy_(z_slow.real)
                self.z_slow_imag.copy_(z_slow.imag)

                fast_new = 0.9 * self.fast_act + 0.1 * act
                slow_new = 0.95 * self.slow_act + 0.05 * act
                delta_act = fast_new - slow_new
                delta_smooth = 0.99 * self.delta_smooth + 0.01 * delta_act

                self.fast_act.copy_(fast_new)
                self.slow_act.copy_(slow_new)
                self.delta_smooth.copy_(delta_smooth)

                new_mag = self.decay * self.thermal_mag \
                          + (1.0 - self.decay) * torch.tanh(act)
                self.thermal_mag.copy_(new_mag)

                phase_plasticity = torch.exp(-self.stiffness * self.thermal_mag)
                input_phase = torch.atan2(z.imag, z.real).mean(dim=0)  # [C, H, W]
                phase_diff = input_phase - self.thermal_phase
                phase_diff = torch.atan2(
                    torch.sin(phase_diff), torch.cos(phase_diff)
                )
                new_phase = self.thermal_phase \
                            + (1.0 - self.decay) * phase_diff * phase_plasticity
                self.thermal_phase.copy_(new_phase)

                # C-matrix path: spatial-pool the state to [C_out] per sample,
                # then run the same channel-wise STDP update as before.
                warmth = (
                    torch.sigmoid((self.thermal_mag - self.T_low) / self.tau)
                    * torch.sigmoid((self.T_high - self.thermal_mag) / self.tau)
                )                                              # [C, H, W]
                salience = warmth * delta_z.abs()              # [C, H, W]
                gated = delta_z * salience                     # [C, H, W] complex

                # Collapse spatial: mean over H, W → [C_out]
                gated_ch = gated.mean(dim=(1, 2))              # [C_out]

                W_proj = self.C_proj_in.weight
                dz_real = torch.matmul(W_proj, gated_ch.real) \
                        - torch.matmul(W_proj, gated_ch.imag)
                dz_imag = torch.matmul(W_proj, gated_ch.real) \
                        + torch.matmul(W_proj, gated_ch.imag)
                dz = torch.complex(dz_real, dz_imag)

                delta_C = torch.outer(dz, dz.conj())

                C_mat = torch.complex(self.C_real, self.C_imag)
                col_norms = (C_mat.real ** 2 + C_mat.imag ** 2).sum(dim=0).sqrt()
                free_mask = (col_norms <= 0.1).float()
                mask_2d = torch.outer(free_mask, free_mask)

                C_flat = C_mat.flatten()
                dC_flat = delta_C.flatten()
                overlap = torch.vdot(C_flat, dC_flat) / (
                    torch.vdot(C_flat, C_flat).real + 1e-8
                )
                delta_C_ortho = delta_C - overlap * C_mat * mask_2d

                new_C = C_mat + mask_2d * (
                    self.psi_C * delta_C_ortho - (1.0 - self.phi_C) * C_mat
                )
                n = new_C.norm()
                if n > self.C_cap:
                    new_C = new_C * (self.C_cap / (n + 1e-8))

                self.C_real.copy_(new_C.real)
                self.C_imag.copy_(new_C.imag)

        # C-matrix read: per-channel broadcast (unchanged pattern)
        C_mat = torch.complex(self.C_real, self.C_imag)
        a_ch = a.real.mean(dim=(2, 3))                    # [B, C_out]
        a_proj = self.C_proj_in(a_ch)                     # [B, small]
        a_small = torch.complex(a_proj, torch.zeros_like(a_proj))
        a_mem = torch.matmul(a_small, C_mat)              # [B, small]
        a_back = self.C_proj_out(a_mem.real)              # [B, C_out]
        a = a + a_back[:, :, None, None]

        if self.training:
            def hook(grad):
                # grad: [B, C_out, H, W], p: [C_out, H, W]
                accepted = grad * p[None, :, :, :]
                blocked = grad * (1.0 - p)[None, :, :, :]

                # Per-position blocked magnitude: mean over batch only
                blocked_mag = blocked.abs().mean(dim=0).clamp(min=1e-6)  # [C,H,W]

                phase_update = self.lr_attack * torch.tanh(blocked_mag)
                self._pending_phase_mem = torch.remainder(
                    self.phi_phase * self.phase_mem + phase_update + math.pi,
                    2.0 * math.pi,
                ) - math.pi

                defensive_strength = (
                    torch.sigmoid((self.thermal_mag - 0.5) * 10.0)
                    * torch.sigmoid(
                        (blocked_mag - self.attack_threshold) * 1000.0
                    )
                )
                self._pending_mag = torch.clamp(
                    self.thermal_mag
                    + self.defensive_boost * defensive_strength,
                    max=1.0,
                )
                return accepted

            if z.requires_grad:
                z.register_hook(hook)

        return a

    def apply_updates(self):
        with torch.no_grad():
            if self._pending_phase_mem is not None:
                self.phase_mem.copy_(self._pending_phase_mem)
                self._pending_phase_mem = None
            if self._pending_mag is not None:
                self.thermal_mag.copy_(self._pending_mag)
                self._pending_mag = None