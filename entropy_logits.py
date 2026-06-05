"""
OpenAI 面试题:Numerically Stable Entropy from Logits (Batch + Streaming)

题面口径(1Point3Acres / PracHub):
  - 给 logits z,计算 softmax(z) 的香农熵 H(单位 nats);logits 可能到 ±1e4,必须数值稳定。
  - Part 2 流式:logits 分块到达,不能存全部,O(1) 额外空间;running max 变化时要 rescale 旧统计量。

稳定推导:设 m = max(z),Z = Σ exp(z_i - m),S = Σ exp(z_i - m)(z_i - m)
    p_i = exp(z_i - m) / Z
    H   = -Σ p_i log p_i = log Z - S / Z         # 永不显式构造 softmax,避免 overflow

本地 harness:无需 pytest,直接 `python entropy_logits.py`;CPU + float64。
oracle:torch.distributions.Categorical(logits=z).entropy()(内部用 logsumexp,稳定)。
"""
import math
import torch

torch.manual_seed(0)
DTYPE = torch.float64


def entropy(logits):
    """一次性稳定熵(nats)。logits: 1D tensor / list。"""
    z = torch.as_tensor(logits, dtype=DTYPE)
    m = z.max()
    e = torch.exp(z - m)
    Z = e.sum()
    S = (e * (z - m)).sum()
    return float(torch.log(Z) - S / Z)


class StreamingEntropy:
    """O(1) 空间流式熵。可喂任意分块;running max 变大时 rescale 旧的 Z / S。"""

    def __init__(self):
        self.m = -math.inf      # running max
        self.Z = 0.0            # Σ exp(z - m)
        self.S = 0.0            # Σ exp(z - m)(z - m)

    def update(self, chunk):
        z = torch.as_tensor(chunk, dtype=DTYPE).reshape(-1)
        if z.numel() == 0:
            return self
        m_new = max(self.m, float(z.max()))
        if m_new > self.m and self.Z > 0.0:
            # 参考点 m -> m_new:旧统计量按 exp(-(m_new-m)) rescale
            d = m_new - self.m              # >= 0
            f = math.exp(-d)
            if f == 0.0:                    # 旧数据被新 max 完全压没,直接清零(防 0*inf)
                self.S, self.Z = 0.0, 0.0
            else:
                self.S = f * (self.S - d * self.Z)   # 先用旧 Z,再缩放 Z
                self.Z = f * self.Z
        self.m = m_new
        e = torch.exp(z - self.m)
        self.Z += float(e.sum())
        self.S += float((e * (z - self.m)).sum())
        return self

    def compute(self):
        if self.Z <= 0.0:
            return 0.0
        return math.log(self.Z) - self.S / self.Z


def _ref(logits):
    z = torch.as_tensor(logits, dtype=DTYPE)
    return float(torch.distributions.Categorical(logits=z).entropy())


def test_matches_reference_basic():
    for case in ([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 0.0], [5.0, 1.0, -2.0, 3.3]):
        assert math.isclose(entropy(case), _ref(case), rel_tol=1e-9, abs_tol=1e-9)


def test_uniform_equals_log_n():
    for n in (2, 5, 17):
        assert math.isclose(entropy([0.0] * n), math.log(n), rel_tol=1e-12)


def test_dominant_logit_near_zero():
    assert entropy([1000.0, 0.0, 0.0]) < 1e-6


def test_extreme_logits_no_overflow():
    for case in ([1e4, 0.0], [-1e4, 0.0], [1e4, 1e4 - 1, 1e4 - 2], [-1e4, -1e4]):
        h = entropy(case)
        assert math.isfinite(h) and h >= -1e-12
        assert math.isclose(h, _ref(case), rel_tol=1e-7, abs_tol=1e-7)


def test_streaming_matches_oneshot():
    z = (torch.randn(1000, dtype=DTYPE) * 3000).tolist()   # 大动态范围
    for chunk in (1, 7, 64, 1000):                         # 任意分块都应一致
        se = StreamingEntropy()
        for i in range(0, len(z), chunk):
            se.update(z[i:i + chunk])
        assert math.isclose(se.compute(), entropy(z), rel_tol=1e-9, abs_tol=1e-9)


def test_streaming_increasing_max_rescales():
    # 让全局 max 在靠后的 chunk 才出现,强制触发 rescale 分支
    se = StreamingEntropy()
    se.update([0.0, 1.0, 2.0])
    se.update([1e4])                       # 新全局 max,迫使旧统计量 rescale
    se.update([-5.0, 3.0])
    full = [0.0, 1.0, 2.0, 1e4, -5.0, 3.0]
    assert math.isclose(se.compute(), entropy(full), rel_tol=1e-9, abs_tol=1e-9)


def test_streaming_single_element():
    se = StreamingEntropy()
    se.update([42.0])
    assert math.isclose(se.compute(), 0.0, abs_tol=1e-12)


if __name__ == "__main__":
    import sys
    tests = sorted(k for k, v in globals().items()
                   if k.startswith("test_") and callable(v))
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
