"""
[FIXED 参考解] Debug GPT 埋雷 · logits 先 softmax 再 CE

cross_entropy 内部已经做了 log-softmax,所以应该喂**原始 logits**,不能先自己 softmax
一遍(否则等于做了两次,梯度/数值都不对)。练习版 buggy.py 先 softmax 了 → loss 错。
本文件是修对后的样子。oracle: 直接用 F.cross_entropy(raw logits) + 构造自信正确的 logits。
"""
import torch
from torch.nn import functional as F


def lm_loss(logits, targets):
    """logits: (N,V) 原始未归一化分数;targets: (N,) 类别下标。"""
    return F.cross_entropy(logits, targets)


def test_matches_cross_entropy():
    torch.manual_seed(0)
    logits = torch.randn(8, 12)
    targets = torch.randint(0, 12, (8,))
    assert torch.allclose(lm_loss(logits, targets), F.cross_entropy(logits, targets))


def test_low_when_confident_correct():
    # 构造:每行在正确类别上给极大 logit → loss ≈ 0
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
