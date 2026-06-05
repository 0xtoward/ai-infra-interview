"""Online Softmax (streaming / FlashAttention core) task."""

TASK = {
    "title": "Online Softmax (streaming)",
    "difficulty": "Medium",
    "group": "⭐ 自定义",          # 归入 IDE 下拉的置顶「自定义」分组
    "function_name": "online_softmax",
    "hint": (
        "Process the last dim in blocks of block_size. Keep a running max m and "
        "running denominator l. Per block: m_new = max(m, block.max(-1)); "
        "l = l*exp(m - m_new) + exp(block - m_new).sum(-1); m = m_new. "
        "Final: softmax = exp(x - m) / l. Same result as torch.softmax(x, dim=-1) "
        "but never materializes all exp at once (the FlashAttention trick)."
    ),
    "tests": [
        {
            "name": "Matches torch.softmax",
            "code": """
import torch
torch.manual_seed(0)
x = torch.randn(4, 50)
out = {fn}(x, block_size=16)
ref = torch.softmax(x, dim=-1)
assert torch.allclose(out, ref, atol=1e-6), f'Max diff: {(out - ref).abs().max():.2e}'
""",
        },
        {
            "name": "Numerically stable (large logits)",
            "code": """
import torch
x = torch.tensor([[1e4, 1e4 - 1.0, 0.0, -1e4]])
out = {fn}(x, block_size=2)
assert torch.isfinite(out).all(), 'overflow / NaN on large logits'
ref = torch.softmax(x, dim=-1)
assert torch.allclose(out, ref, atol=1e-6)
assert torch.allclose(out.sum(dim=-1), torch.ones(out.shape[0]), atol=1e-6)
""",
        },
        {
            "name": "Block-size invariant",
            "code": """
import torch
torch.manual_seed(1)
x = torch.randn(2, 30)
a = {fn}(x, block_size=4)
b = {fn}(x, block_size=7)
assert torch.allclose(a, b, atol=1e-6), 'different block sizes should give the same result'
""",
        },
        {
            "name": "Non-aligned block size",
            "code": """
import torch
torch.manual_seed(2)
x = torch.randn(3, 17)
out = {fn}(x, block_size=5)            # 17 not divisible by 5
ref = torch.softmax(x, dim=-1)
assert torch.allclose(out, ref, atol=1e-6), 'must handle a final partial block'
""",
        },
        {
            "name": "Gradient flow",
            "code": """
import torch
x = torch.randn(2, 12, requires_grad=True)
{fn}(x, block_size=4).sum().backward()
assert x.grad is not None, 'x.grad is None'
""",
        },
    ],
}
