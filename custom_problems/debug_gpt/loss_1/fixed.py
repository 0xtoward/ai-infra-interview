"""
[FIXED 参考解] Debug GPT 埋雷 · loss target 未 shift

自监督语言模型 loss:位置 t 的 logits 该预测**下一个** token idx[t+1]。即用 logits[:, :-1]
预测 idx[:, 1:]。练习版 buggy.py **忘了 shift**(让位置 t 预测当前 token)→ loss 全错。
本文件是修对后的样子。oracle: 手算正确的 shifted cross-entropy + 构造能预测下一 token 的 logits。
"""
import torch
from torch.nn import functional as F


def lm_loss(logits, idx):
    """logits: (B,T,V) —— 模型对输入 idx(B,T) 每个位置的预测;返回下一 token 的交叉熵。"""
    B, T, V = logits.shape
    return F.cross_entropy(logits[:, :-1].reshape(-1, V), idx[:, 1:].reshape(-1))


def test_matches_shifted_ce():
    torch.manual_seed(0)
    B, T, V = 2, 7, 11
    logits = torch.randn(B, T, V)
    idx = torch.randint(0, V, (B, T))
    expected = F.cross_entropy(logits[:, :-1].reshape(-1, V), idx[:, 1:].reshape(-1))
    assert torch.allclose(lm_loss(logits, idx), expected)


def test_low_when_predicts_next():
    # 构造:位置 t 的 logits 强烈指向 idx[t+1] → 正确 shifted loss ≈ 0
    torch.manual_seed(0)
    B, T, V = 1, 6, 10
    idx = torch.randint(0, V, (B, T))
    logits = torch.zeros(B, T, V)
    for t in range(T - 1):
        logits[0, t, idx[0, t + 1]] = 20.0
    assert lm_loss(logits, idx).item() < 1e-3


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
