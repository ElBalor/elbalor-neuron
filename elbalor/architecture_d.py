"""
Architecture D — Anti-Rupture + Amplified Phase Memory with Graduated Defense,
Complex-STDP cross-neuron memory, self-contained Pearl-style causality
(rungs 1, 2, 3), and true inference-time continual learning.

Three complex memory matrices:
    C_obs     — observational associations      P(j | i)
    C_do      — interventional effects          P(j | do(i))
    C_struct  — cross-domain invariant edges    structural mechanisms

Task bias modes:
    "fixed"     — one bias vector per task (original behavior, needs num_tasks)
    "none"      — no task bias, shared bias only
    "emergent"  — single shared bias, task partitioning emerges from thermal state

Inference-time continual learning:
    Set inference_learning=True. Base weights stay frozen; memory writes
    (C_obs, C_do, phase_mem, thermal state) continue in eval mode, self-
    regulated by the autonomy gates (Boring-Shit Filter, Brain-Rot Shield).
"""

import math
import torch
import torch.nn as nn
from ._dtype import ComplexStateModule
from .activation import NecroComplexActivation
from .causal_graph import CausalGraph


class ArchD_STDP_Linear(ComplexStateModule):
    """Complex STDP memory core.

    Subclasses :class:`~elbalor._dtype.ComplexStateModule` because its thermal
    state, ``phase_mem`` and the ``C_*`` matrices are rebuilt into complex
    tensors with ``torch.complex`` on every step: cast to bf16 they raise
    "Expected both inputs to be Half, Float or Double tensors", so the guard
    pins the complex tracks to complex64 and their real companions to float32.
    """

    def __init__(self, in_features, out_features, num_tasks=None,
                 stiffness=10.0, decay=0.999, tau_freeze=0.3,
                 phi_phase=0.999, p_min=0.0,
                 lr_attack=0.1, attack_threshold=1e-3, defensive_boost=0.01,
                 psi_C=0.005, phi_C=0.99, C_cap=0.5,
                 T_low=0.2, T_high=0.7, tau=0.05,
                 psi_do=0.01, domain_var_eps=1e-3,
                 intervention_fraction=0.1, intervention_value=0.0,
                 do_self_intervention=True,
                 task_bias_mode="fixed",
                 inference_learning=False,
                 boredom_threshold=0.25,
                 overheat_threshold=0.95):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.cfloat)
        )
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.cfloat))
        nn.init.xavier_uniform_(self.weight.real, gain=1.0)
        nn.init.zeros_(self.weight.imag)

        # ── Metabolic state ──
        self.register_buffer("thermal_mag", torch.zeros(out_features))
        self.register_buffer("thermal_phase", torch.zeros(out_features))
        self.register_buffer("phase_mem", torch.zeros(out_features))
        self.register_buffer("fast_act", torch.zeros(out_features))
        self.register_buffer("slow_act", torch.zeros(out_features))
        self.register_buffer("delta_smooth", torch.zeros(out_features))

        self.small_dim = max(1, min(64, out_features // 4))

        # ── C_obs ──
        self.register_buffer("C_real", torch.zeros(self.small_dim, self.small_dim))
        self.register_buffer("C_imag", torch.zeros(self.small_dim, self.small_dim))

        # ── C_do ──
        self.register_buffer("C_do_real", torch.zeros(self.small_dim, self.small_dim))
        self.register_buffer("C_do_imag", torch.zeros(self.small_dim, self.small_dim))

        # ── C_struct ──
        self.register_buffer("C_struct_real", torch.zeros(self.small_dim, self.small_dim))
        self.register_buffer("C_struct_imag", torch.zeros(self.small_dim, self.small_dim))

        # ── Welford accumulators ──
        self.register_buffer("C_domain_mean_real", torch.zeros(self.small_dim, self.small_dim))
        self.register_buffer("C_domain_mean_imag", torch.zeros(self.small_dim, self.small_dim))
        self.register_buffer("C_domain_M2_real", torch.zeros(self.small_dim, self.small_dim))
        self.register_buffer("C_domain_M2_imag", torch.zeros(self.small_dim, self.small_dim))
        self.register_buffer("C_domain_count", torch.tensor(0.0))

        self.C_proj_in = nn.Linear(out_features, self.small_dim, bias=False)
        self.C_proj_out = nn.Linear(self.small_dim, out_features, bias=False)
        nn.init.xavier_uniform_(self.C_proj_in.weight, gain=0.1)
        nn.init.zeros_(self.C_proj_out.weight)

        # ── Complex traces ──
        self.register_buffer("z_fast_real", torch.zeros(out_features))
        self.register_buffer("z_fast_imag", torch.zeros(out_features))
        self.register_buffer("z_slow_real", torch.zeros(out_features))
        self.register_buffer("z_slow_imag", torch.zeros(out_features))
        self.register_buffer("time_counter", torch.tensor(0.0))

        # ── Task bias (three modes) ──
        if task_bias_mode == "fixed":
            if num_tasks is None:
                raise ValueError("task_bias_mode='fixed' requires num_tasks")
            self.task_biases = nn.ParameterList([
                nn.Parameter(torch.zeros(out_features, dtype=torch.cfloat))
                for _ in range(num_tasks)
            ])
            for t in range(num_tasks):
                nn.init.xavier_uniform_(
                    self.task_biases[t].real.unsqueeze(0), gain=0.1
                )
            self.task_bias = None
            self.num_tasks = num_tasks
        elif task_bias_mode == "none":
            self.task_biases = None
            self.task_bias = None
            self.num_tasks = None
        elif task_bias_mode == "emergent":
            self.task_biases = None
            self.task_bias = nn.Parameter(
                torch.zeros(out_features, dtype=torch.cfloat)
            )
            nn.init.xavier_uniform_(self.task_bias.real.unsqueeze(0), gain=0.1)
            self.num_tasks = None
        else:
            raise ValueError(f"unknown task_bias_mode: {task_bias_mode}")
        self.task_bias_mode = task_bias_mode

        # ── Hyperparameters ──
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

        self.psi_do = psi_do
        self.domain_var_eps = domain_var_eps
        self.intervention_fraction = intervention_fraction
        self.intervention_value = intervention_value
        self.do_self_intervention = do_self_intervention
        self.lambda_do = 1.0
        self.lambda_struct = 1.0
        self.use_structural_readout = False

        # ── Inference-time continual learning ──
        self.inference_learning = inference_learning
        self.boredom_threshold = boredom_threshold
        self.overheat_threshold = overheat_threshold
        self._psi_scale = 1.0     # modulated by autonomy gates each step

        self._pending_phase_mem = None
        self._pending_mag = None

    # ─────────────────────────────────────────────────────────
    # Snapshot / restore
    # ─────────────────────────────────────────────────────────
    def snapshot(self):
        return {n: b.clone() for n, b in self._buffers.items()}

    def restore(self, snap):
        with torch.no_grad():
            for n, v in snap.items():
                self._buffers[n].copy_(v)

    # ─────────────────────────────────────────────────────────
    # Autonomy gates
    # ─────────────────────────────────────────────────────────
    def _autonomy_gate(self):
        """
        Returns a psi scale in {-1, 0, +1} based on running activity and
        maximum thermal state. Called only when learning_now is True.

        - Boring-Shit Filter: mean slow_act < boredom_threshold → scale = 0
        - Brain-Rot Shield:   max thermal_mag > overheat_threshold → scale = -1
        - Otherwise:          scale = +1
        """
        mean_act = self.slow_act.mean().item()
        max_T = self.thermal_mag.max().item()
        if mean_act < self.boredom_threshold:
            return 0.0
        if max_T > self.overheat_threshold:
            return -1.0
        return 1.0

    # ─────────────────────────────────────────────────────────
    # Input intervention
    # ─────────────────────────────────────────────────────────
    def _intervene_input(self, x):
        B, F = x.shape
        n = max(1, int(F * self.intervention_fraction))
        x_do = x.clone()
        scores = torch.rand(B, F, device=x.device)
        topn_idx = torch.topk(scores, n, dim=1).indices
        x_do.scatter_(1, topn_idx, self.intervention_value)
        return x_do

    def _compute_delta_C(self, activation, warmth, delta_z, proj_weight):
        act = activation.detach().abs().mean(dim=0)
        salience = warmth * act * delta_z.abs()
        gated = delta_z * salience
        W = proj_weight
        dzr = torch.matmul(W, gated.real) - torch.matmul(W, gated.imag)
        dzi = torch.matmul(W, gated.real) + torch.matmul(W, gated.imag)
        dz = torch.complex(dzr, dzi)
        return torch.outer(dz, dz.conj())

    # ─────────────────────────────────────────────────────────
    # Forward
    # ─────────────────────────────────────────────────────────
    def forward(self, x, task_idx=0):
        # ── Base projection ──
        z = x @ self.weight.t() + self.bias
        if self.task_bias_mode == "fixed":
            z = z + self.task_biases[task_idx]
        elif self.task_bias_mode == "emergent":
            z = z + self.task_bias
        # "none": no extra term

        # ── Permeability mask and phase ──
        p_raw = 1.0 - torch.tanh(self.thermal_mag / self.tau_freeze)
        p = torch.clamp(p_raw, min=self.p_min, max=1.0)
        frozen_mask = (1.0 - p).unsqueeze(0)
        phase_total = self.thermal_phase + frozen_mask * self.phase_mem

        a = NecroComplexActivation.apply(z, phase_total)

        # ── Learning condition ──
        learning_now = self.training or self.inference_learning

        # ── Memory writes (no gradients needed) ──
        if learning_now:
            with torch.no_grad():
                # Autonomy gates: modulate psi at inference.
                # During training they are bypassed (scale = 1).
                if self.training:
                    self._psi_scale = 1.0
                else:
                    self._psi_scale = self._autonomy_gate()

                self.time_counter += 1.0
                t = self.time_counter.item()
                ph = 2.0 * math.pi * t / 1_000_000.0

                act_obs = a.detach().abs().mean(dim=0)
                current = torch.complex(act_obs * math.cos(ph),
                                        act_obs * math.sin(ph))

                z_fast = torch.complex(self.z_fast_real, self.z_fast_imag)
                z_slow = torch.complex(self.z_slow_real, self.z_slow_imag)
                z_fast = 0.9 * z_fast + 0.1 * current
                z_slow = 0.95 * z_slow + 0.05 * current
                delta_z = z_fast - z_slow

                self.z_fast_real.copy_(z_fast.real)
                self.z_fast_imag.copy_(z_fast.imag)
                self.z_slow_real.copy_(z_slow.real)
                self.z_slow_imag.copy_(z_slow.imag)

                fast_new = 0.9 * self.fast_act + 0.1 * act_obs
                slow_new = 0.95 * self.slow_act + 0.05 * act_obs
                delta_act = fast_new - slow_new
                delta_smooth = 0.99 * self.delta_smooth + 0.01 * delta_act

                self.fast_act.copy_(fast_new)
                self.slow_act.copy_(slow_new)
                self.delta_smooth.copy_(delta_smooth)

                new_mag = self.decay * self.thermal_mag \
                          + (1.0 - self.decay) * torch.tanh(act_obs)
                self.thermal_mag.copy_(new_mag)

                phase_plasticity = torch.exp(-self.stiffness * self.thermal_mag)
                input_phase = torch.atan2(z.imag, z.real).mean(dim=0)
                phase_diff = input_phase - self.thermal_phase
                phase_diff = torch.atan2(
                    torch.sin(phase_diff), torch.cos(phase_diff)
                )
                new_phase = self.thermal_phase \
                            + (1.0 - self.decay) * phase_diff * phase_plasticity
                self.thermal_phase.copy_(new_phase)

                warmth = (
                    torch.sigmoid((self.thermal_mag - self.T_low) / self.tau)
                    * torch.sigmoid((self.T_high - self.thermal_mag) / self.tau)
                )

                # Observational write
                delta_C_obs = self._compute_delta_C(
                    a, warmth, delta_z, self.C_proj_in.weight
                )
                self._update_C_obs(delta_C_obs, self._psi_scale)

                # Interventional write
                if self.do_self_intervention:
                    x_do = self._intervene_input(x)
                    z_do = x_do @ self.weight.t() + self.bias
                    if self.task_bias_mode == "fixed":
                        z_do = z_do + self.task_biases[task_idx]
                    elif self.task_bias_mode == "emergent":
                        z_do = z_do + self.task_bias

                    a_do = NecroComplexActivation.apply(z_do, phase_total)
                    delta_C_do = self._compute_delta_C(
                        a_do, warmth, delta_z, self.C_proj_in.weight
                    )
                    self._update_C_do(delta_C_do, self._psi_scale)

        # ── Readout ──
        a_small = self.C_proj_in(a.real) + 0j

        C_obs = torch.complex(self.C_real, self.C_imag)
        C_do = torch.complex(self.C_do_real, self.C_do_imag)
        C_st = torch.complex(self.C_struct_real, self.C_struct_imag)

        if self.use_structural_readout:
            C_combined = C_obs + self.lambda_do * C_do + self.lambda_struct * C_st
        else:
            C_combined = C_obs + self.lambda_do * C_do

        a_mem = torch.matmul(a_small, C_combined)
        a = a + self.C_proj_out(a_mem.real)

        # ── Backward hook (training only) ──
        if self.training:
            def hook(grad):
                accepted = grad * p.unsqueeze(0)
                blocked = grad * (1.0 - p.unsqueeze(0))
                blocked_mag = blocked.norm(dim=0).clamp(min=1e-6)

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
                    self.thermal_mag + self.defensive_boost * defensive_strength,
                    max=1.0,
                )
                return accepted

            z.register_hook(hook)

        return a

    # ─────────────────────────────────────────────────────────
    # Memory writes
    # ─────────────────────────────────────────────────────────
    def _update_C_obs(self, delta_C, psi_scale=1.0):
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
            psi_scale * self.psi_C * delta_C_ortho - (1.0 - self.phi_C) * C_mat
        )
        n = new_C.norm()
        if n > self.C_cap:
            new_C = new_C * (self.C_cap / (n + 1e-8))

        self.C_real.copy_(new_C.real)
        self.C_imag.copy_(new_C.imag)

    def _update_C_do(self, delta_C, psi_scale=1.0):
        C_mat = torch.complex(self.C_do_real, self.C_do_imag)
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
            psi_scale * self.psi_do * delta_C_ortho - (1.0 - self.phi_C) * C_mat
        )
        n = new_C.norm()
        if n > self.C_cap:
            new_C = new_C * (self.C_cap / (n + 1e-8))

        self.C_do_real.copy_(new_C.real)
        self.C_do_imag.copy_(new_C.imag)

    # ─────────────────────────────────────────────────────────
    # Pearl queries
    # ─────────────────────────────────────────────────────────
    def do_query(self, activation_real, intervention_idx,
                 intervention_value=0.0):
        """Rung 2: E[effect | do(feature_i = intervention_value)]."""
        a_do = activation_real.clone()
        a_do[..., intervention_idx] = intervention_value

        C_causal = torch.complex(self.C_do_real, self.C_do_imag)
        if self.use_structural_readout:
            C_causal = C_causal + torch.complex(
                self.C_struct_real, self.C_struct_imag
            )

        a_small = self.C_proj_in(a_do) + 0j
        effect = torch.matmul(a_small, C_causal)
        return self.C_proj_out(effect.real)

    def counterfactual_query(self, a_observed, y_observed,
                             intervention_idx, intervention_value=0.0,
                             use_structural=False):
        """
        Rung 3. Pearl's three steps:
          1. Abduction: U = y_observed - f_obs(a_observed)
          2. Action:    a_do = do(i = v) on the activation
          3. Prediction: y_cf = f_do(a_do) + U
        """
        with torch.no_grad():
            a_obs_small = self.C_proj_in(a_observed) + 0j
            C_obs = torch.complex(self.C_real, self.C_imag)
            y_hat_obs = self.C_proj_out(torch.matmul(a_obs_small, C_obs).real)
            U = y_observed - y_hat_obs

            a_do = a_observed.clone()
            a_do[..., intervention_idx] = intervention_value

            a_do_small = self.C_proj_in(a_do) + 0j
            C_do = torch.complex(self.C_do_real, self.C_do_imag)
            if use_structural:
                C_do = C_do + torch.complex(
                    self.C_struct_real, self.C_struct_imag
                )
            y_cf = self.C_proj_out(torch.matmul(a_do_small, C_do).real)
            return y_cf + U

    # ─────────────────────────────────────────────────────────
    # Structural memory
    # ─────────────────────────────────────────────────────────
    def commit_domain(self):
        with torch.no_grad():
            self.C_domain_count += 1.0
            n = self.C_domain_count.item()

            delta_r = self.C_do_real - self.C_domain_mean_real
            self.C_domain_mean_real += delta_r / n
            self.C_domain_M2_real += delta_r * (
                self.C_do_real - self.C_domain_mean_real
            )

            delta_i = self.C_do_imag - self.C_domain_mean_imag
            self.C_domain_mean_imag += delta_i / n
            self.C_domain_M2_imag += delta_i * (
                self.C_do_imag - self.C_domain_mean_imag
            )

            if n >= 2:
                var_r = self.C_domain_M2_real / (n - 1)
                var_i = self.C_domain_M2_imag / (n - 1)

                w_r = 1.0 / (var_r + self.domain_var_eps)
                w_i = 1.0 / (var_i + self.domain_var_eps)

                w_r = w_r / (w_r.max() + 1e-8)
                w_i = w_i / (w_i.max() + 1e-8)

                self.C_struct_real.copy_(self.C_do_real * w_r)
                self.C_struct_imag.copy_(self.C_do_imag * w_i)

    def enable_structural_readout(self, enable=True):
        self.use_structural_readout = enable

    # ─────────────────────────────────────────────────────────
    # Causal graph
    # ─────────────────────────────────────────────────────────
    def build_graph(self, threshold=0.01, use_do=False):
        if use_do:
            C = torch.complex(self.C_do_real, self.C_do_imag)
        else:
            C = torch.complex(self.C_real, self.C_imag)
        return CausalGraph(threshold).build_from_C(C)

    # ─────────────────────────────────────────────────────────
    # Apply pending writes
    # ─────────────────────────────────────────────────────────
    def apply_updates(self):
        with torch.no_grad():
            if self._pending_phase_mem is not None:
                self.phase_mem.copy_(self._pending_phase_mem)
                self._pending_phase_mem = None
            if self._pending_mag is not None:
                self.thermal_mag.copy_(self._pending_mag)
                self._pending_mag = None