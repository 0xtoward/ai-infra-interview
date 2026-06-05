"""My solutions to the KV-cache-adjacent hard problems.

Run:  PYTHONPATH=. python my_solutions.py
Each function/class is defined at module level, then check(task_id) grabs the
same-named object from this module's globals and runs the judge's tests.

Covered: 08 rmsnorm · 24 rope · 10 gqa · 13 gpt2_block · 25 flash_attention
"""

import math

import torch
import torch.nn as nn
from torch_judge import check


# ── 08 RMSNorm ──────────────────────────────────────────────────────────────
def rms_norm(x, weight, eps=1e-6):
    # No mean subtraction (unlike LayerNorm) — just scale by the RMS over the
    # feature dim, then apply the learned per-feature weight.
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x / rms * weight


# ── 24 Rotary Position Embedding ─────────────────────────────────────────────
def apply_rope(q, k):
    # q, k: (B, S, D) with D even. Interleaved-pair convention: rotate each
    # adjacent (even, odd) pair by angle = pos / 10000^(2i/D).
    def rotate(x):
        B, S, D = x.shape
        half = D // 2
        i = torch.arange(half, dtype=x.dtype, device=x.device)
        freqs = 1.0 / (10000.0 ** (2 * i / D))          # (half,)
        pos = torch.arange(S, dtype=x.dtype, device=x.device)
        angle = torch.outer(pos, freqs)                 # (S, half)
        cos, sin = angle.cos(), angle.sin()
        x_e, x_o = x[..., 0::2], x[..., 1::2]           # even / odd of each pair
        rot_e = x_e * cos - x_o * sin
        rot_o = x_e * sin + x_o * cos
        return torch.stack((rot_e, rot_o), dim=-1).flatten(-2)  # interleave back

    return rotate(q), rotate(k)


# ── 10 Grouped Query Attention ───────────────────────────────────────────────
class GroupQueryAttention(nn.Module):
    def __init__(self, d_model, num_heads, num_kv_heads):
        super().__init__()
        assert d_model % num_heads == 0
        assert num_heads % num_kv_heads == 0
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, num_heads * self.d_k)       # -> (d_model, d_model)
        self.W_k = nn.Linear(d_model, num_kv_heads * self.d_k)    # fewer KV heads
        self.W_v = nn.Linear(d_model, num_kv_heads * self.d_k)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, S, _ = x.shape
        H, KV, d_k = self.num_heads, self.num_kv_heads, self.d_k
        q = self.W_q(x).view(B, S, H, d_k).transpose(1, 2)        # (B, H, S, d_k)
        k = self.W_k(x).view(B, S, KV, d_k).transpose(1, 2)       # (B, KV, S, d_k)
        v = self.W_v(x).view(B, S, KV, d_k).transpose(1, 2)
        k = k.repeat_interleave(H // KV, dim=1)                   # share KV across groups
        v = v.repeat_interleave(H // KV, dim=1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)
        out = scores.softmax(dim=-1) @ v                          # (B, H, S, d_k)
        out = out.transpose(1, 2).reshape(B, S, H * d_k)
        return self.W_o(out)


# ── 13 GPT-2 Transformer Block ───────────────────────────────────────────────
class GPT2Block(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def _causal_attn(self, x):
        B, T, C = x.shape
        H, d_k = self.num_heads, self.d_k
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, H, d_k).transpose(1, 2)                  # (B, H, T, d_k)
        k = k.view(B, T, H, d_k).transpose(1, 2)
        v = v.view(B, T, H, d_k).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        out = scores.softmax(dim=-1) @ v
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.proj(out)

    def forward(self, x):
        x = x + self._causal_attn(self.ln1(x))                   # pre-norm residual
        x = x + self.mlp(self.ln2(x))
        return x


# ── 25 Flash Attention (tiled, online softmax) ───────────────────────────────
def flash_attention(Q, K, V, block_size):
    # Outer loop over Q blocks, inner over K/V blocks. Online softmax keeps a
    # running max (m) and denominator (l), rescaling the accumulator whenever a
    # new block raises the max. Result is exact -> block-size invariant.
    B, S, D = Q.shape
    scale = 1.0 / math.sqrt(D)
    out_blocks = []
    for qs in range(0, S, block_size):
        Qb = Q[:, qs:qs + block_size]                            # (B, bq, D)
        bq = Qb.shape[1]
        m = torch.full((B, bq, 1), float("-inf"), dtype=Q.dtype, device=Q.device)
        l = torch.zeros((B, bq, 1), dtype=Q.dtype, device=Q.device)
        acc = torch.zeros((B, bq, D), dtype=Q.dtype, device=Q.device)
        for ks in range(0, S, block_size):
            Kb = K[:, ks:ks + block_size]                        # (B, bk, D)
            Vb = V[:, ks:ks + block_size]
            s = (Qb @ Kb.transpose(1, 2)) * scale                # (B, bq, bk)
            m_new = torch.maximum(m, s.max(dim=-1, keepdim=True).values)
            alpha = torch.exp(m - m_new)                         # rescale prior stats
            p = torch.exp(s - m_new)                             # (B, bq, bk)
            l = l * alpha + p.sum(dim=-1, keepdim=True)
            acc = acc * alpha + p @ Vb                           # (B, bq, D)
            m = m_new
        out_blocks.append(acc / l)
    return torch.cat(out_blocks, dim=1)


if __name__ == "__main__":
    for task in ["rmsnorm", "rope", "gqa", "gpt2_block", "flash_attention"]:
        check(task)
