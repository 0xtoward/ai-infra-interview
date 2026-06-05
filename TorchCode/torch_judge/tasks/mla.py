"""Multi-head Latent Attention (MLA, DeepSeek-V2/V3/V4 core) task."""

TASK = {
    "title": "MLA (Multi-head Latent Attention)",
    "difficulty": "Hard",
    "group": "⭐ DeepSeek-V4",
    "function_name": "MLA",
    "hint": (
        "Two-stage low-rank projections (the latent is what DeepSeek caches). Build these exact "
        "submodules (all nn.Linear bias=False, norms = nn.RMSNorm): q_a_proj(d→q_lora_rank), "
        "q_a_norm, q_b_proj(q_lora_rank→H*qk_head_dim); kv_a_proj(d→kv_lora_rank), kv_a_norm, "
        "kv_b_proj(kv_lora_rank→H*(qk_head_dim+v_head_dim)); o_proj(H*v_head_dim→d). forward(x): "
        "q = q_b_proj(q_a_norm(q_a_proj(x))) → (B,H,T,qk_head_dim); kv = kv_b_proj(kv_a_norm("
        "kv_a_proj(x))) split per head into K(qk_head_dim) and V(v_head_dim); causal attention "
        "with scale 1/sqrt(qk_head_dim); o_proj. (Real MLA also puts a decoupled RoPE on an extra "
        "qk_rope_head_dim segment + shared k_pe — omitted here to focus on the latent compression.)"
    ),
    "tests": [
        {
            "name": "Output shape",
            "code": """
import torch
torch.manual_seed(0)
m = {fn}(d_model=64, num_heads=4, q_lora_rank=24, kv_lora_rank=16, qk_head_dim=16, v_head_dim=16)
out = m(torch.randn(2, 6, 64))
assert out.shape == (2, 6, 64), f'shape {out.shape}'
""",
        },
        {
            "name": "Low-rank bottleneck shapes (the latent compression)",
            "code": """
import torch, torch.nn as nn
m = {fn}(d_model=64, num_heads=4, q_lora_rank=24, kv_lora_rank=16, qk_head_dim=16, v_head_dim=16)
assert isinstance(m.kv_a_proj, nn.Linear) and m.kv_a_proj.weight.shape == (16, 64), 'kv_a_proj: d→kv_lora_rank'
assert m.q_a_proj.weight.shape == (24, 64), 'q_a_proj: d→q_lora_rank'
assert m.kv_b_proj.weight.shape == (4 * (16 + 16), 16), 'kv_b_proj: kv_lora_rank → H*(qk+v)'
assert m.q_b_proj.weight.shape == (4 * 16, 24), 'q_b_proj: q_lora_rank → H*qk'
assert m.o_proj.weight.shape == (64, 4 * 16), 'o_proj: H*v → d'
""",
        },
        {
            "name": "Matches reference (up-project then standard causal attention)",
            "code": """
import torch, math
from torch.nn import functional as F
torch.manual_seed(1)
B, T, d, H, qk, vh = 2, 7, 64, 4, 16, 16
m = {fn}(d_model=d, num_heads=H, q_lora_rank=24, kv_lora_rank=16, qk_head_dim=qk, v_head_dim=vh)
x = torch.randn(B, T, d)
out = m(x)
# reconstruct using the module's OWN submodules → mathematically identical MLA
q = m.q_b_proj(m.q_a_norm(m.q_a_proj(x))).view(B, T, H, qk).transpose(1, 2)
kv = m.kv_b_proj(m.kv_a_norm(m.kv_a_proj(x))).view(B, T, H, qk + vh).transpose(1, 2)
K, V = kv.split([qk, vh], dim=-1)
att = (q @ K.transpose(-2, -1)) / math.sqrt(qk)
causal = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
att = att.masked_fill(causal, float('-inf')).softmax(dim=-1)
ref = m.o_proj((att @ V).transpose(1, 2).reshape(B, T, H * vh))
assert torch.allclose(out, ref, atol=1e-5), f'max diff {(out-ref).abs().max():.2e}'
""",
        },
        {
            "name": "Causality — future doesn't affect past",
            "code": """
import torch
torch.manual_seed(2)
m = {fn}(d_model=32, num_heads=4, q_lora_rank=16, kv_lora_rank=12, qk_head_dim=8, v_head_dim=8)
x = torch.randn(1, 6, 32)
c = 3
out1 = m(x)
x2 = x.clone(); x2[:, c:] = torch.randn_like(x2[:, c:])
out2 = m(x2)
assert torch.allclose(out1[:, :c], out2[:, :c], atol=1e-5), 'future leaked into past'
""",
        },
        {
            "name": "Gradient flow to all params",
            "code": """
import torch
torch.manual_seed(0)
m = {fn}(d_model=32, num_heads=4, q_lora_rank=16, kv_lora_rank=12, qk_head_dim=8, v_head_dim=8)
x = torch.randn(1, 5, 32, requires_grad=True)
m(x).sum().backward()
assert x.grad is not None, 'x.grad is None'
n_grad = sum(1 for p in m.parameters() if p.grad is not None)
assert n_grad == sum(1 for _ in m.parameters()), 'not all params got gradients'
""",
        },
    ],
}
