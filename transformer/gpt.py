"""
nanoGPT-style transformer with Elbàlor ArchD FFN.

The FFN replaces GELU with the full metabolic neuron — complex weights,
thermal state, phase memory, causal matrices, orthogonal freeze. The
attention layer is a standard softmax for now; swap in QSA later.

For base pretraining we use AdamW + p_min=1.0 (nothing blocked, standard
LM training). For continual finetuning we switch to SGD + p_min=0.0.

The base residual stream stays real. Only the FFN is complex.

Elbàlor FFN handles (B, T, C) inputs by flattening (B, T) into one
batch dimension before the metabolic layer, then reshaping back. This
means the neuron sees B*T independent vectors per forward pass.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from elbalor import ArchD_STDP_Linear, project_gradients_orthogonal


# ─────────────────────────────────────────────────────────────
# Attention — standard softmax (QSA slot)
# ─────────────────────────────────────────────────────────────
class CausalSelfAttention(nn.Module):
    """
    Standard causal self-attention. Drop-in replacement point for QSA:
    keep the (B, T, C) -> (B, T, C) signature, everything else can change.
    """
    def __init__(self, n_embd, n_head, block_size, dropout=0.1):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.n_embd = n_embd
        self.head_dim = n_embd // n_head
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=True)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=True)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size))
                  .view(1, 1, block_size, block_size),
            persistent=False,
        )

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


# ─────────────────────────────────────────────────────────────
# Elbàlor FFN
# ─────────────────────────────────────────────────────────────
class ElbalorFFN(nn.Module):
    """
    SwiGLU-shaped FFN where every projection is an ArchD metabolic layer.

        gate = ArchD(d_model -> d_ff)(x_c)
        up   = ArchD(d_model -> d_ff)(x_c)
        h    = gate * up
        y    = ArchD(d_ff -> d_model)(h).real

    All three layers carry thermal state, phase memory, and causal matrices.
    The residual stream stays real because we take `.real` on the last one.

    Input (B, T, C) is flattened to (B*T, C) before the metabolic layer and
    reshaped back afterward. The neuron sees B*T independent vectors per
    forward pass.

    Set `use_elbalor=False` to fall back to a plain GELU FFN for baselines.
    """
    def __init__(self, d_model, d_ff, num_tasks, dropout=0.1,
                 use_elbalor=True, p_min=1.0):
        super().__init__()
        self.use_elbalor = use_elbalor
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_tasks = num_tasks

        if use_elbalor:
            self.gate = ArchD_STDP_Linear(d_model, d_ff, num_tasks,
                                          p_min=p_min, task_bias_mode="fixed")
            self.up   = ArchD_STDP_Linear(d_model, d_ff, num_tasks,
                                          p_min=p_min, task_bias_mode="fixed")
            self.down = ArchD_STDP_Linear(d_ff, d_model, num_tasks,
                                          p_min=p_min, task_bias_mode="fixed")
        else:
            self.gate = nn.Linear(d_model, d_ff, bias=False)
            self.up   = nn.Linear(d_model, d_ff, bias=False)
            self.down = nn.Linear(d_ff, d_model, bias=False)

        self.drop = nn.Dropout(dropout)

    def forward(self, x, task_idx=0):
        if self.use_elbalor:
            B, T, C = x.shape
            # Flatten batch and time: (B, T, C) -> (B*T, C)
            x_flat = x.reshape(B * T, C)

            x_c = torch.complex(x_flat, torch.zeros_like(x_flat))
            g = self.gate(x_c, task_idx)                 # (B*T, d_ff) complex
            u = self.up(x_c, task_idx)                   # (B*T, d_ff) complex
            h = g * u                                    # (B*T, d_ff) complex
            y_flat = self.down(h, task_idx).real         # (B*T, d_model) real

            # Reshape back: (B*T, d_model) -> (B, T, d_model)
            y = y_flat.reshape(B, T, C)
        else:
            g = F.gelu(self.gate(x))
            u = self.up(x)
            h = g * u
            y = self.down(h)
        return self.drop(y)

    def apply_therma_updates(self):
        if not self.use_elbalor:
            return
        self.gate.apply_updates()
        self.up.apply_updates()
        self.down.apply_updates()

    def set_p_min(self, value):
        if not self.use_elbalor:
            return
        self.gate.p_min = value
        self.up.p_min = value
        self.down.p_min = value

    def commit_domain(self):
        if not self.use_elbalor:
            return
        self.gate.commit_domain()
        self.up.commit_domain()
        self.down.commit_domain()

    def get_therma_layers(self):
        if not self.use_elbalor:
            return []
        return [self.gate, self.up, self.down]


# ─────────────────────────────────────────────────────────────
# Block
# ─────────────────────────────────────────────────────────────
class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, num_tasks, dropout=0.1,
                 ffn_mult=4, use_elbalor=True, p_min=1.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = ElbalorFFN(
            n_embd, ffn_mult * n_embd, num_tasks,
            dropout=dropout, use_elbalor=use_elbalor, p_min=p_min,
        )

    def forward(self, x, task_idx=0):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x), task_idx)
        return x


# ─────────────────────────────────────────────────────────────
# GPT
# ─────────────────────────────────────────────────────────────
class GPT(nn.Module):
    def __init__(self, vocab_size, n_layer=6, n_head=6, n_embd=384,
                 block_size=256, num_tasks=1, dropout=0.1, ffn_mult=4,
                 use_elbalor=True, p_min=1.0):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.block_size = block_size
        self.num_tasks = num_tasks
        self.use_elbalor = use_elbalor

        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            Block(n_embd, n_head, block_size, num_tasks,
                  dropout=dropout, ffn_mult=ffn_mult,
                  use_elbalor=use_elbalor, p_min=p_min)
            for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        # weight tying
        self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)
        # scale residual projections
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, task_idx=0):
        B, T = idx.shape
        assert T <= self.block_size
        pos = torch.arange(T, device=idx.device)

        tok = self.wte(idx)
        pos_emb = self.wpe(pos)
        x = self.drop(tok + pos_emb)

        for block in self.blocks:
            x = block(x, task_idx)

        x = self.ln_f(x)

        if targets is None:
            logits = self.lm_head(x[:, [-1], :])
            return logits, None
        logits = self.lm_head(x)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            ignore_index=-1,
        )
        return logits, loss

    def apply_therma_updates(self):
        for b in self.blocks:
            b.ffn.apply_therma_updates()

    def set_p_min(self, value):
        for b in self.blocks:
            b.ffn.set_p_min(value)

    def commit_domain(self):
        for b in self.blocks:
            b.ffn.commit_domain()

    def get_therma_layers(self):
        out = []
        for b in self.blocks:
            out.extend(b.ffn.get_therma_layers())
        return out

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None,
                 task_idx=0):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond, task_idx=task_idx)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def configure_optimizers(self, weight_decay, lr, betas, device_type):
        decay, no_decay = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.dim() >= 2:
                decay.append(p)
            else:
                no_decay.append(p)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=betas)