"""Architecture C — Per-Neuron Timing-Based STDP (v3)."""

import math
import torch
import torch.nn as nn
from .activation import NecroComplexActivation


class PerNeuronSTDPLinear(nn.Module):
    """
    Architecture C: per-neuron timing-based phase memory.
    Fast/slow traces feed a low-pass filtered differential.
    Plasticity floor p_min = 0.10.
    """

    def __init__(self, in_features, out_features, num_tasks,
                 stiffness=10.0, decay=0.999, tau_freeze=0.3,
                 psi_phase=0.10, phi_phase=0.99, p_min=0.10):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.cfloat))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.cfloat))
        nn.init.xavier_uniform_(self.weight.real, gain=1.0)
        nn.init.zeros_(self.weight.imag)

        self.register_buffer("thermal_mag", torch.zeros(out_features))
        self.register_buffer("thermal_phase", torch.zeros(out_features))
        self.register_buffer("phase_mem", torch.zeros(out_features))
        self.register_buffer("fast_act", torch.zeros(out_features))
        self.register_buffer("slow_act", torch.zeros(out_features))
        self.register_buffer("delta_smooth", torch.zeros(out_features))

        self.task_biases = nn.ParameterList([
            nn.Parameter(torch.zeros(out_features, dtype=torch.cfloat))
            for _ in range(num_tasks)
        ])

        self.stiffness = stiffness
        self.decay = decay
        self.tau_freeze = tau_freeze
        self.psi_phase = psi_phase
        self.phi_phase = phi_phase
        self.p_min = p_min
        self._pending_mag = None
        self._pending_phase = None
        self._pending_phase_mem = None
        self._pending_fast = None
        self._pending_slow = None
        self._pending_delta_smooth = None

    def forward(self, x, task_idx):
        z = x @ self.weight.t() + self.bias + self.task_biases[task_idx]

        p_raw = 1.0 - torch.tanh(self.thermal_mag / self.tau_freeze)
        p = torch.clamp(p_raw, min=self.p_min, max=1.0)

        frozen_mask = (1.0 - p).unsqueeze(0)
        phase_total = self.thermal_phase + frozen_mask * self.phase_mem

        a = NecroComplexActivation.apply(z, phase_total)

        if self.training:
            p_unsq = p.unsqueeze(0)

            def hook(grad):
                return grad * p_unsq

            z.register_hook(hook)

            with torch.no_grad():
                activity = a.detach().abs().mean(dim=0)

                fast_new = 0.9 * self.fast_act + 0.1 * activity
                slow_new = 0.95 * self.slow_act + 0.05 * activity
                delta_act = fast_new - slow_new
                delta_smooth = 0.99 * self.delta_smooth + 0.01 * delta_act

                new_phase_mem = self.phi_phase * self.phase_mem + self.psi_phase * delta_smooth
                new_phase_mem = torch.clamp(new_phase_mem, -math.pi, math.pi)

                new_mag = self.decay * self.thermal_mag + (1 - self.decay) * torch.tanh(activity)
                phase_plasticity = torch.exp(-self.stiffness * self.thermal_mag)
                input_phase = torch.atan2(z.imag, z.real).mean(dim=0)
                phase_diff = input_phase - self.thermal_phase
                phase_diff = torch.atan2(torch.sin(phase_diff), torch.cos(phase_diff))
                new_phase = self.thermal_phase + (1 - self.decay) * phase_diff * phase_plasticity

                self._pending_mag = new_mag
                self._pending_phase = new_phase
                self._pending_phase_mem = new_phase_mem
                self._pending_fast = fast_new
                self._pending_slow = slow_new
                self._pending_delta_smooth = delta_smooth

        return a

    def apply_updates(self):
        if self._pending_mag is not None:
            self.thermal_mag.copy_(self._pending_mag)
            self._pending_mag = None
        if self._pending_phase is not None:
            self.thermal_phase.copy_(self._pending_phase)
            self._pending_phase = None
        if self._pending_phase_mem is not None:
            self.phase_mem.copy_(self._pending_phase_mem)
            self._pending_phase_mem = None
        if self._pending_fast is not None:
            self.fast_act.copy_(self._pending_fast)
            self._pending_fast = None
        if self._pending_slow is not None:
            self.slow_act.copy_(self._pending_slow)
            self._pending_slow = None
        if self._pending_delta_smooth is not None:
            self.delta_smooth.copy_(self._pending_delta_smooth)
            self._pending_delta_smooth = None
