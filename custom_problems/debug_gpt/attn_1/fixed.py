"""
[FIXED 参考解] Debug GPT 埋雷 · causal mask

紧凑多头自注意力(fork 自 minGPT)。练习版 buggy.py 里**因果 mask 被改坏**,导致第 t 个
token 能看到未来 → 跑测试 `test_causality` 红。本文件是修对后的样子。

oracle: 用 torch 自带 F.scaled_dot_product_attention(is_causal=True) 当"正确答案";
另有因果性 property 测试(改未来 token 不应改变过去位置的输出)。
"""
import math

import torch
import torch.nn as nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        assert n_embd % n_head == 0
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
        )

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(C, dim=2)
        hd = C // self.n_head
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)   # (B, nh, T, hd)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))   # 因果 mask
        att = F.softmax(att, dim=-1)
        y = att @ v                                          # (B, nh, T, hd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


# ── 测试工具 ────────────────────────────────────────────────────────────────
def _build(seed=0, n_embd=32, n_head=4, T=6, B=2):
    torch.manual_seed(seed)
    m = CausalSelfAttention(n_embd, n_head, block_size=16).eval()
    x = torch.randn(B, T, n_embd)
    return m, x


def _sdpa_reference(m, x):
    B, T, C = x.size()
    q, k, v = m.c_attn(x).split(C, dim=2)
    hd = C // m.n_head
    q = q.view(B, T, m.n_head, hd).transpose(1, 2)
    k = k.view(B, T, m.n_head, hd).transpose(1, 2)
    v = v.view(B, T, m.n_head, hd).transpose(1, 2)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    return m.c_proj(y)


def test_matches_sdpa():
    m, x = _build()
    with torch.no_grad():
        assert torch.allclose(m(x), _sdpa_reference(m, x), atol=1e-5)


def test_causality():
    m, x = _build()
    k = 3
    with torch.no_grad():
        out1 = m(x)
        x2 = x.clone()
        x2[:, k:] = torch.randn_like(x2[:, k:])      # 改未来 token
        out2 = m(x2)
    assert torch.allclose(out1[:, :k], out2[:, :k], atol=1e-5), "未来 token 影响了过去 → 不因果"


if __name__ == "__main__":
    import sys
    tests = sorted(k for k, v in globals().items() if k.startswith("test_") and callable(v))
    fails = 0
    for name in tests:
        try:
            globals()[name]()
            print(f"  ✓ {name}")
        except Exception as e:
            fails += 1
            print(f"  ✗ {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - fails}/{len(tests)} passed")
    sys.exit(1 if fails else 0)
