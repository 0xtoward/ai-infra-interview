"""DeepSeek Sparse Attention (DSA) — lightning indexer + top-k sparse attention task."""

TASK = {
    "title": "DSA (Lightning Indexer + Sparse Attn)",
    "difficulty": "Hard",
    "group": "⭐ DeepSeek-V4",
    "function_name": "DSAttention",
    "hint": (
        "A lightweight 'lightning indexer' (separate, smaller than the main heads) scores each "
        "(query t, past key s) and the same top_k keys are selected for all main heads. Index score: "
        "I[t,s] = Σ_j w[t,j] · ReLU(qi[t,j] · ki[s,j]), where qi=wq_index(x), ki=wk_index(x) reshaped "
        "to (B,T,index_n_heads,index_head_dim) and w=w_proj(x) is (B,T,index_n_heads) per-(query,head) "
        "weights. Causal-mask I (future=-inf), take top_k keys per query. Main attention: q/k/v from "
        "q_proj/k_proj/v_proj (B,H,T,head_dim), scores=q@kᵀ/√head_dim, mask future AND non-selected "
        "keys to -inf, softmax, @v, o_proj. top_k>=T ⇒ full causal attention. (Real DSA runs the "
        "indexer in FP8 with custom kernels — not required here.)"
    ),
    "tests": [
        {
            "name": "Output shape",
            "code": """
import torch
torch.manual_seed(0)
m = {fn}(d_model=48, num_heads=4, head_dim=12, index_n_heads=3, index_head_dim=8, top_k=3)
out = m(torch.randn(2, 7, 48))
assert out.shape == (2, 7, 48), f'shape {out.shape}'
""",
        },
        {
            "name": "Lightning indexer is a separate lightweight module",
            "code": """
import torch, torch.nn as nn
m = {fn}(d_model=48, num_heads=4, head_dim=12, index_n_heads=3, index_head_dim=8, top_k=3)
assert isinstance(m.wq_index, nn.Linear) and m.wq_index.weight.shape == (3 * 8, 48), 'wq_index: d→index_n_heads*index_head_dim'
assert m.wk_index.weight.shape == (3 * 8, 48), 'wk_index dims'
assert m.w_proj.weight.shape == (3, 48), 'w_proj: d→index_n_heads (per-head query weights)'
assert m.q_proj.weight.shape == (4 * 12, 48), 'main q_proj: d→num_heads*head_dim'
""",
        },
        {
            "name": "top_k >= T equals full causal attention",
            "code": """
import torch, math
from torch.nn import functional as F
torch.manual_seed(1)
B, T, d, H, hd = 2, 6, 48, 4, 12
m = {fn}(d_model=d, num_heads=H, head_dim=hd, index_n_heads=3, index_head_dim=8, top_k=T)
x = torch.randn(B, T, d)
q = m.q_proj(x).view(B, T, H, hd).transpose(1, 2)
k = m.k_proj(x).view(B, T, H, hd).transpose(1, 2)
v = m.v_proj(x).view(B, T, H, hd).transpose(1, 2)
ref = m.o_proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, H * hd))
assert torch.allclose(m(x), ref, atol=1e-5), f'max diff {(m(x)-ref).abs().max():.2e}'
""",
        },
        {
            "name": "top_k=1 attends only to the indexer's argmax key",
            "code": """
import torch
from torch.nn import functional as F
torch.manual_seed(2)
B, T, d, H, hd, IH, Id = 2, 5, 48, 4, 12, 3, 8
m = {fn}(d_model=d, num_heads=H, head_dim=hd, index_n_heads=IH, index_head_dim=Id, top_k=1)
x = torch.randn(B, T, d)
# reconstruct the lightning-indexer score from the module's OWN submodules
qi = m.wq_index(x).view(B, T, IH, Id)
ki = m.wk_index(x).view(B, T, IH, Id)
w = m.w_proj(x)
dot = torch.einsum('bqhd,bshd->bqsh', qi, ki)
idx = (w.unsqueeze(2) * F.relu(dot)).sum(-1)
idx = idx.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float('-inf'))
jstar = idx.argmax(dim=-1)                                  # (B,T)
v = m.v_proj(x).view(B, T, H, hd).transpose(1, 2)
pick = torch.gather(v, 2, jstar.unsqueeze(1).unsqueeze(-1).expand(B, H, T, hd))
exp = m.o_proj(pick.transpose(1, 2).reshape(B, T, H * hd))
assert torch.allclose(m(x), exp, atol=1e-5), 'top_k=1 should attend only to the top index key'
""",
        },
        {
            "name": "Causality",
            "code": """
import torch
torch.manual_seed(3)
m = {fn}(d_model=32, num_heads=4, head_dim=8, index_n_heads=2, index_head_dim=8, top_k=2)
x = torch.randn(1, 6, 32)
c = 3
out1 = m(x)
x2 = x.clone(); x2[:, c:] = torch.randn_like(x2[:, c:])
out2 = m(x2)
assert torch.allclose(out1[:, :c], out2[:, :c], atol=1e-5), 'future leaked into past'
""",
        },
        {
            "name": "Gradient flows through the main attention path",
            "code": """
import torch
torch.manual_seed(0)
m = {fn}(d_model=32, num_heads=4, head_dim=8, index_n_heads=2, index_head_dim=8, top_k=2)
x = torch.randn(1, 5, 32, requires_grad=True)
m(x).sum().backward()
assert x.grad is not None, 'x.grad is None'
# main projections must receive gradient (the indexer is selection-only / top-k is discrete,
# so the indexer weights get NO gradient here — in real DSA it's trained with a separate KL loss)
for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
    assert getattr(m, name).weight.grad is not None, f'{name} should receive gradient'
""",
        },
    ],
}
