"""
[PRACTICE / BUGGY] Debug · 语言模型 loss

这个分类交叉熵 loss 有**一处 bug**,数值与正确实现对不上。跑 `python buggy.py` 会有测试红。
自己定位并修好,让 2 项全绿。改对后的样子见 fixed.py(建议先自己 debug 再看)。
背景: logits(N,V) 是每个样本的原始未归一化分数,targets(N,) 是类别下标。
"""
import torch
from torch.nn import functional as F


def lm_loss(logits, targets):
    return F.cross_entropy(F.softmax(logits, dim=-1), targets)


def test_matches_cross_entropy():
    torch.manual_seed(0)
    logits = torch.randn(8, 12)
    targets = torch.randint(0, 12, (8,))
    assert torch.allclose(lm_loss(logits, targets), F.cross_entropy(logits, targets))


def test_low_when_confident_correct():
    torch.manual_seed(0)
    N, V = 5, 7
    targets = torch.randint(0, V, (N,))
    logits = torch.zeros(N, V)
    for i in range(N):
        logits[i, targets[i]] = 20.0
    assert lm_loss(logits, targets).item() < 1e-3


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
