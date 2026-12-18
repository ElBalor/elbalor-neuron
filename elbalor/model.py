"""MLP wrapper for Architecture D."""

import torch
import torch.nn as nn

from .architecture_d import ArchD_STDP_Linear


class ArchD_MLP(nn.Module):
    def _apply(self, fn, recurse=True):
        out = super()._apply(fn, recurse)
        for _h in getattr(self, "heads", []):
            _h.to(torch.float32)
        for _name, _buf in list(self._buffers.items()):
            if torch.is_floating_point(_buf):
                self._buffers[_name] = _buf.to(torch.float32)
        return out

    def __init__(self, input_dim=784, hidden_dims=(256, 256),
                 output_dim=10, num_tasks=None, p_min=0.0,
                 task_bias_mode="fixed",
                 inference_learning=False,
                 **layer_kwargs):
        """
        MLP wrapper for Architecture D.

        task_bias_mode:
            "fixed"     — one bias vector per task, needs num_tasks
            "none"      — no task bias
            "emergent"  — single shared bias, no task index needed

        inference_learning:
            If True, memory writes continue in eval mode. Base weights
            stay frozen; C_obs, C_do, phase_mem and thermal state adapt.

        **layer_kwargs:
            Forwarded to ArchD_STDP_Linear (psi_C, C_cap, do_self_intervention,
            boredom_threshold, overheat_threshold, etc.).
        """
        super().__init__()

        if task_bias_mode == "fixed" and num_tasks is None:
            raise ValueError("task_bias_mode='fixed' requires num_tasks")

        self.task_bias_mode = task_bias_mode
        self.num_tasks = num_tasks

        self.fc1 = ArchD_STDP_Linear(
            input_dim, hidden_dims[0], num_tasks,
            p_min=p_min, task_bias_mode=task_bias_mode,
            inference_learning=inference_learning,
            **layer_kwargs,
        )
        self.fc2 = ArchD_STDP_Linear(
            hidden_dims[0], hidden_dims[1], num_tasks,
            p_min=p_min, task_bias_mode=task_bias_mode,
            inference_learning=inference_learning,
            **layer_kwargs,
        )

        # Heads: one per task in fixed mode, single head otherwise.
        if task_bias_mode == "fixed":
            self.heads = nn.ModuleList([
                nn.Linear(hidden_dims[1] * 2, output_dim)
                for _ in range(num_tasks)
            ])
        else:
            # Emergent / none: one shared head.
            self.heads = nn.ModuleList([
                nn.Linear(hidden_dims[1] * 2, output_dim)
            ])

    # ─────────────────────────────────────────────────────────
    # Forward
    # ─────────────────────────────────────────────────────────
    def forward(self, x, task_idx=0):
        in_dtype = x.dtype
        x = torch.complex(x.float(), torch.zeros_like(x, dtype=torch.float32))
        h = self.fc1(x, task_idx)
        h = self.fc2(h, task_idx)
        h = torch.cat([h.real, h.imag], dim=-1)

        if self.task_bias_mode == "fixed":
            return self.heads[task_idx](h).to(in_dtype)
        return self.heads[0](h).to(in_dtype)

    # ─────────────────────────────────────────────────────────
    # Optimizer parameter set
    # ─────────────────────────────────────────────────────────
    def get_task_parameters(self, task_idx=0):
        """
        Returns parameters that the optimizer is allowed to see for
        the current task. Prior tasks' heads and biases are excluded —
        this is the first plumbing mechanism.
        """
        params = [self.fc1.weight, self.fc1.bias]
        if self.fc1.task_bias_mode == "fixed":
            params.append(self.fc1.task_biases[task_idx])

        params += [self.fc2.weight, self.fc2.bias]
        if self.fc2.task_bias_mode == "fixed":
            params.append(self.fc2.task_biases[task_idx])

        if self.task_bias_mode == "fixed":
            params += list(self.heads[task_idx].parameters())
        else:
            params += list(self.heads[0].parameters())

        return params

    # ─────────────────────────────────────────────────────────
    # State management
    # ─────────────────────────────────────────────────────────
    def apply_therma_updates(self):
        self.fc1.apply_updates()
        self.fc2.apply_updates()

    def commit_domain(self):
        self.fc1.commit_domain()
        self.fc2.commit_domain()

    def enable_structural_readout(self, enable=True):
        self.fc1.enable_structural_readout(enable)
        self.fc2.enable_structural_readout(enable)

    def set_p_min(self, value):
        self.fc1.p_min = value
        self.fc2.p_min = value

    def set_inference_learning(self, enable=True):
        """Toggle inference-time continual learning on both layers."""
        self.fc1.inference_learning = enable
        self.fc2.inference_learning = enable

    def snapshot(self):
        return {"fc1": self.fc1.snapshot(), "fc2": self.fc2.snapshot()}

    def restore(self, s):
        self.fc1.restore(s["fc1"])
        self.fc2.restore(s["fc2"])

    # ─────────────────────────────────────────────────────────
    # Introspection
    # ─────────────────────────────────────────────────────────
    def causal_stats(self):
        return {
            "C_obs":    self.fc1.C_real.norm().item()        + self.fc2.C_real.norm().item(),
            "C_do":     self.fc1.C_do_real.norm().item()     + self.fc2.C_do_real.norm().item(),
            "C_struct": self.fc1.C_struct_real.norm().item() + self.fc2.C_struct_real.norm().item(),
        }

    def build_graph(self, threshold=0.01, use_do=False):
        """Return two CausalGraphs, one per layer (fc1, fc2)."""
        return {
            "fc1": self.fc1.build_graph(threshold, use_do),
            "fc2": self.fc2.build_graph(threshold, use_do),
        }