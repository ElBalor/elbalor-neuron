"""Base complex linear layer with thermal state and phase plasticity."""

import math
import torch
import torch.nn as nn
from .activation import NecroComplexActivation


class NecroComplexLinear(nn.Module):
    """
    Complex linear layer with thermal state tracking and phase plasticity.
    Used as the foundation for Architectures A/B/C/D.
    """

    def __init__(self, in_features, out_features, num_tasks,
                 stiffness=10.0, decay=0.999, tau_freeze=0.3):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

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
        for t in range(num_tasks):
            nn.init.xavier_uniform_(self.task_biases[t].real.unsqueeze(0), gain=0.01)

        self.stiffness = stiffness
        self.decay = decay
        self.tau_freeze = tau_freeze
        self._pending_mag = None
        self._pending_phase = None

    def forward(self, x, task_idx):
        z = x @ self.weight.t() + self.bias + self.task_biases[task_idx]

        if self.training:
            permeability = 1.0 - torch.tanh(self.thermal_mag / self.tau_freeze)
            if z.requires_grad:
                z.register_hook(lambda grad: grad * permeability.unsqueeze(0))

        a = NecroComplexActivation.apply(z, self.thermal_phase)

        if self.training:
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

    def snapshot(self):
        return {n: b.clone() for n, b in self._buffers.items()}

    def restore(self, snap):
        with torch.no_grad():
            for n, v in snap.items():
                self._buffers[n].copy_(v)