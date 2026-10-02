"""Architecture A — Phase Reserve (local)."""

import math
import torch
import torch.nn as nn
from .activation import NecroComplexActivation


class PhaseReserveLinear(nn.Module):
    """
    Architecture A: local phase reserve.
    Blocked gradient averaged over batch and accumulated in a per-neuron reserve.
    """

    def __init__(self, in_features, out_features, num_tasks,
                 stiffness=10.0, decay=0.999, tau_freeze=0.3, lr_phase=0.01):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.cfloat))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.cfloat))
        nn.init.xavier_uniform_(self.weight.real, gain=0.1)
        nn.init.zeros_(self.weight.imag)

        self.register_buffer("thermal_mag", torch.zeros(out_features))
        self.register_buffer("thermal_phase", torch.zeros(out_features))
        self.register_buffer("phase_reserve", torch.zeros(out_features))

        self.task_biases = nn.ParameterList([
            nn.Parameter(torch.zeros(out_features, dtype=torch.cfloat))
            for _ in range(num_tasks)
        ])

        self.stiffness = stiffness
        self.decay = decay
        self.tau_freeze = tau_freeze
        self.lr_phase = lr_phase
        self._pending_mag = None
        self._pending_phase = None
        self._pending_reserve = None

    def forward(self, x, task_idx):
        z = x @ self.weight.t() + self.bias + self.task_biases[task_idx]
        phase_total = self.thermal_phase + self.phase_reserve
        a = NecroComplexActivation.apply(z, phase_total)

        if self.training:
            p = 1.0 - torch.tanh(self.thermal_mag / self.tau_freeze)

            def hook(grad):
                accepted = grad * p.unsqueeze(0)
                blocked = grad * (1.0 - p.unsqueeze(0))
                blocked_mean = blocked.mean(dim=0)
                reserve = self.phase_reserve + self.lr_phase * blocked_mean.real
                self._pending_reserve = (torch.tanh(reserve) * math.pi).detach()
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
        if self._pending_reserve is not None:
            self.phase_reserve.copy_(self._pending_reserve)
            self._pending_reserve = None
