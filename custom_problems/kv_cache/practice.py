"""
[PRACTICE 空模板] MiniGPT + KV Cache

填好 4 处 `your code here`,然后跑自带 harness 自测:
    PYTHONPATH=llm_efficiency python custom_problems/kv_cache/practice.py
(顶部已插 sys.path,直接 python 本文件通常也能 import mingpt)
完整 21 个 pytest: PYTHONPATH=llm_efficiency pytest llm_efficiency/tests/test_kv_cache.py
参考解: ../../llm_efficiency/kv_cache/kv_cache.py

4 个评分组件:
  1) CausalSelfAttention_kv.forward — 拼历史 k/v + cache-aware 因果 mask
  2) Block_kv.forward               — 把 cache 穿过 attn,保持残差结构
  3) GPT_kv.forward                 — 只算未缓存的新 token;position 从 past_length 起
  4) GPT_kv.generate_kv             — 先 prefill 整个 prompt,之后每步只喂 1 个新 token
"""
import os
import sys
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "llm_efficiency"))
from mingpt.model import GPT, NewGELU


@dataclass
class Config:
    n_head: int = 3
    n_embd: int = 15
    block_size: int = 11
    embd_pdrop: float = 0.1
    resid_pdrop: float = 0.1
    attn_pdrop: float = 0.1


class CausalSelfAttention_kv(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.attn_pdrop)
        self.resid_dropout = nn.Dropout(config.resid_pdrop)
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            ),
        )
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.block_size = config.block_size

    def forward(self, x, kv_cache=None):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # ─── your code here ─────────────────────────────────────────────
        # 1) KV cache 存在 head-split 之前,形状 (B, seq, C)。若 kv_cache 非空,
        #    把 past_k/past_v 拼到 k/v 前面(dim=1);再把完整 k/v 存为新 cache。
        # 2) 切 head: q 只含新 token -> (B,nh,T,hs); k/v 含全部 Tk=past+new。
        # 3) att = q@k^T / sqrt(hs); mask 用 bias[:, :, Tk-T:Tk, :Tk]
        #    (新 query 行 × 全 key 列); softmax; dropout; @ v; 合并 head -> (B,T,C)。
        # 4) y = resid_dropout(c_proj(y)); return y, kv_cache
        # ────────────────────────────────────────────────────────────────
        raise NotImplementedError


class Block_kv(nn.Module):
    """an unassuming Transformer block"""

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention_kv(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = nn.ModuleDict(
            dict(
                c_fc=nn.Linear(config.n_embd, 4 * config.n_embd),
                c_proj=nn.Linear(4 * config.n_embd, config.n_embd),
                act=NewGELU(),
                dropout=nn.Dropout(config.resid_pdrop),
            )
        )
        m = self.mlp
        self.mlpf = lambda x: m.dropout(m.c_proj(m.act(m.c_fc(x))))

    def forward(self, x, kv_cache=None):
        # ─── your code here ─────────────────────────────────────────────
        # 把 cache 穿过 attn,保持和 baseline Block 相同的残差结构:
        #   attn_out, kv_cache = self.attn(self.ln_1(x), kv_cache=kv_cache)
        #   x = x + attn_out;  x = x + self.mlpf(self.ln_2(x));  return x, kv_cache
        # ────────────────────────────────────────────────────────────────
        raise NotImplementedError


class GPT_kv(GPT):
    def __init__(self, config):
        super().__init__(config)
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.embd_pdrop),
                h=nn.ModuleList([Block_kv(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd),
            )
        )
        self.n_layer = config.n_layer
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def forward(self, idx, targets=None, kv_cache=None, compute_first=False):
        device = idx.device
        b, t = idx.size()
        assert t <= self.block_size, f"seq len {t} > block size {self.block_size}"

        # ─── your code here ─────────────────────────────────────────────
        # 1) past_length: compute_first / 无 cache 时为 0;否则 = 已缓存长度
        #    (= kv_cache[0][0].size(1),layer-0 的 k cache 形状 (B, past, C))。
        # 2) 只处理未缓存的新 token: idx_new = idx[:, past_length:];
        #    position 从 past_length 起 (经典 KV bug:位置必须接着算)。
        # 3) tok_emb + pos_emb -> drop;逐层过 block,compute_first/无 cache 时
        #    该层 cache 传 None,否则传 kv_cache[i];收集 new_kv_cache。
        # 4) ln_f -> lm_head 得 logits;有 targets 算 cross_entropy(ignore_index=-1)。
        # 5) kv_cache is None -> return logits, loss;否则 return logits, loss, new_kv_cache
        # ────────────────────────────────────────────────────────────────
        raise NotImplementedError

    @torch.no_grad()
    def generate_kv(self, idx, max_new_tokens, temperature=1.0, do_sample=False, top_k=None):
        # ─── your code here ─────────────────────────────────────────────
        # 1) kv_cache = [None] * self.n_layer
        # 2) Prefill: self(idx, kv_cache=kv_cache, compute_first=True) 编码整个 prompt。
        # 3) 循环 max_new_tokens 次:取最后一步 logits/temperature -> (可选 top_k) ->
        #    softmax -> sample 或 argmax 得 idx_next;append;
        #    再 self(idx, kv_cache=kv_cache) 只编码新 token。
        # 4) return idx
        # ────────────────────────────────────────────────────────────────
        raise NotImplementedError


if __name__ == "__main__":
    # 复用参考解同款 harness(Step 1~7),填对即逐项 PASS。
    from mingpt.model import Block

    total_pass = total_fail = 0

    def check(name, condition):
        global total_pass, total_fail
        if condition:
            print(f"  [PASS] {name}"); total_pass += 1
        else:
            print(f"  [FAIL] {name}"); total_fail += 1

    config = Config()
    torch.manual_seed(0)
    x = torch.randn(6, config.block_size, config.n_embd)
    try:
        csa_kv = CausalSelfAttention_kv(config)
        csa_ref_cls = type("R", (), {})  # placeholder
        out, kv = csa_kv(x)
        check("CausalSelfAttention_kv returns (out, kv)", isinstance(kv, (list, tuple)) and len(kv) == 2)
        check("output shape (B,T,C)", out.shape == x.shape)
    except Exception as e:
        print(f"  [ERROR] {type(e).__name__}: {e}")
    print(f"\n{total_pass} passed, {total_fail} failed  (完整校验见 tests/test_kv_cache.py)")
