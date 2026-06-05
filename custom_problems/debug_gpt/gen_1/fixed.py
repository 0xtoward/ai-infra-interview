"""
[FIXED 参考解] Debug GPT 埋雷 · 采样 top_k

generate 里的 **top_k 过滤写反了**:本该保留 logits 最大的 k 个候选,buggy.py 却把最大的几个
剔掉、保留最小的。后果:贪心解码(do_sample=False)在 top_k 下选出的不再是全局 argmax。
本文件是修对后的样子。
"""
import math

import torch
import torch.nn as nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head
        self.register_buffer(
            "bias", torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
        )

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(C, dim=2)
        hd = C // self.n_head
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab=24, n_embd=32, n_head=4, block_size=16, n_layer=2):
        super().__init__()
        self.block_size = block_size
        self.wte = nn.Embedding(vocab, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))      # (B, T, vocab)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, do_sample=False, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.block_size else idx[:, -self.block_size:]
            logits = self(idx_cond)[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("Inf")   # 保留最大的 top_k 个
            probs = F.softmax(logits, dim=-1)
            if do_sample:
                idx_next = torch.multinomial(probs, num_samples=1)
            else:
                _, idx_next = torch.topk(probs, k=1, dim=-1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


def _build(seed=0):
    torch.manual_seed(seed)
    m = TinyGPT().eval()
    idx = torch.randint(0, 24, (1, 5))
    return m, idx


def test_greedy_deterministic():
    m, idx = _build()
    a = m.generate(idx, max_new_tokens=5, do_sample=False)
    b = m.generate(idx, max_new_tokens=5, do_sample=False)
    assert torch.equal(a, b)


def test_greedy_topk_keeps_argmax():
    m, idx = _build()
    with torch.no_grad():
        argmax = m(idx)[:, -1, :].argmax(dim=-1)          # 全局最大 logit 的 token
    out = m.generate(idx, max_new_tokens=1, do_sample=False, top_k=3)
    assert torch.equal(out[:, -1], argmax), "贪心+top_k 选出的应是全局 argmax"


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
