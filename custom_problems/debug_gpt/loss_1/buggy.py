"""
[PRACTICE / BUGGY] Debug · 语言模型 loss

这个自监督 LM loss 有**一处 bug**,数值与正确实现对不上。跑 `python buggy.py` 会有测试红。
自己定位并修好,让 2 项全绿。改对后的样子见 fixed.py(建议先自己 debug 再看)。
背景: logits(B,T,V) 是模型对输入 idx(B,T) 每个位置的预测。
"""
import torch
from torch.nn import functional as F


def lm_loss(logits, idx):
    B, T, V = logits.shape
    return F.cross_entropy(logits.reshape(-1, V), idx.reshape(-1))


def test_matches_shifted_ce():
    torch.manual_seed(0)
    B, T, V = 2, 7, 11
    logits = torch.randn(B, T, V)
    idx = torch.randint(0, V, (B, T))
    expected = F.cross_entropy(logits[:, :-1].reshape(-1, V), idx[:, 1:].reshape(-1))
    assert torch.allclose(lm_loss(logits, idx), expected)


def test_low_when_predicts_next():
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
