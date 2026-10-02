"""Architecture B — Phase Memory Matrix (global)."""

import torch
import torch.nn as nn
from .activation import NecroComplexActivation


class PhaseMemoryLinear(nn.Module):
    """
    Architecture B: global complex memory matrix C ∈ C^(d × d).
    Outer-product update: delta_C = q_block outer conj(k), C <- phi*C + psi*delta_C.
    """

    def __init__(self, in_features, out_features, num_tasks,
                 stiffness=10.0, decay=0.999, tau_freeze=0.3,
                 small_dim=64, phi_mem=0.95, psi_mem=0.005):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.cfloat))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.cfloat))
        nn.init.xavier_uniform_(self.weight.real, gain=0.1)
        nn.init.zeros_(self.weight.imag)

        self.register_buffer("thermal_mag", torch.zeros(out_features))
        self.register_buffer("thermal_phase", torch.zeros(out_features))

        self.task_biases = nn.ParameterList([
            nn.Parameter(torch.zeros(out_features, dtype=torch.cfloat))
            for _ in range(num_tasks)
        ])

        self.proj_in = nn.Linear(out_features, small_dim, bias=False).to(torch.cfloat)
        self.proj_out = nn.Linear(small_dim, out_features, bias=False)

        self.register_buffer("C_real", torch.zeros(small_dim, small_dim))
        self.register_buffer("C_imag", torch.zeros(small_dim, small_dim))

        self.stiffness = stiffness
        self.decay = decay
        self.tau_freeze = tau_freeze
        self.phi_mem = phi_mem
        self.psi_mem = psi_mem
        self._pending_mag = None
        self._pending_phase = None
        self._pending_C = None

    def forward(self, x, task_idx):
        z = x @ self.weight.t() + self.bias + self.task_biases[task_idx]

        q = self.proj_in(z)
        C = torch.complex(self.C_real, self.C_imag)
        r = torch.matmul(q, C)
        phase_shift = self.proj_out(r.real)

        phase_total = self.thermal_phase + phase_shift
        a = NecroComplexActivation.apply(z, phase_total)

        if self.training:
            p = 1.0 - torch.tanh(self.thermal_mag / self.tau_freeze)

            def hook(grad):
                accepted = grad * p.unsqueeze(0)
                blocked = grad * (1.0 - p.unsqueeze(0))
                blocked_mean = blocked.mean(dim=0)
                key = self.proj_in(z.mean(dim=0))
                q_block = self.proj_in(blocked_mean)
                delta_C = torch.outer(q_block, key.conj())
                new_C = self.phi_mem * C + self.psi_mem * delta_C
                norm = new_C.norm()
                if norm > 1.0:
                    new_C = new_C * (1.0 / (norm + 1e-8))
                self._pending_C = new_C.detach()
                return accepted

            z.register_hook(hook)

            with torch.no_grad():
                activity = torch.tanh(a.abs().mean(dim=0))
                new_mag = self.decay * self.thermal_mag + (1 - self.decay) * activity
                phase_plasticity = torch.exp(-self.stiffness * self.thermal_mag)
                input_phase = torch.atan2(z.imag, z.real).mean(dim=0)
                phase_diff = input_phase - self.thermal_phase
                phase_diff = torch.atan2(torch.sin(phase_diff), torch.cos(phase_diff))
                new_phase = self.thermal_phase + (1 - self.decay) * phase_diff * phase_plasticity
                self._pending_mag = new_mag
                self._pending_phase = new_phase

        return a

    def apply_updates(self):
        if self._pending_mag is not None:
            self.thermal_mag.copy_(self._pending_mag)
            self._pending_mag = None
        if self._pending_phase is not None:
            self.thermal_phase.copy_(self._pending_phase)
            self._pending_phase = None
        if self._pending_C is not None:
            self.C_real.copy_(self._pending_C.real)
            self.C_imag.copy_(self._pending_C.imag)
            self._pending_C = None
