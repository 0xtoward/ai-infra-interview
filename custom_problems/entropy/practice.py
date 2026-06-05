"""
[PRACTICE 空模板] Numerically Stable Entropy from Logits (Batch + Streaming)

实现 entropy() 与 StreamingEntropy,然后 `python practice.py` 自测。
参考解: 见 ../../entropy_logits.py

稳定推导: 设 m = max(z), Z = Σ exp(z_i - m), S = Σ exp(z_i - m)(z_i - m)
    p_i = exp(z_i - m) / Z
    H   = -Σ p_i log p_i = log Z - S / Z         # 永不显式构造 softmax,避免 overflow
Part 2 流式: logits 分块到达,O(1) 额外空间;running max 变大时要 rescale 旧统计量。
"""
import math
import torch

torch.manual_seed(0)
DTYPE = torch.float64


def entropy(logits):
    """一次性稳定熵(nats)。logits: 1D tensor / list。
    提示: m=z.max(); e=exp(z-m); Z=e.sum(); S=(e*(z-m)).sum(); return logZ - S/Z"""
    # your code here
    raise NotImplementedError


class StreamingEntropy:
    """O(1) 空间流式熵。可喂任意分块;running max 变大时 rescale 旧的 Z / S。"""

    def __init__(self):
        self.m = -math.inf      # running max
        self.Z = 0.0            # Σ exp(z - m)
        self.S = 0.0            # Σ exp(z - m)(z - m)

    def update(self, chunk):
        # 提示:
        #   m_new = max(self.m, chunk.max())
        #   若 m_new > self.m 且已有数据: 设 d=m_new-self.m, f=exp(-d)
        #       self.S = f*(self.S - d*self.Z);  self.Z = f*self.Z   # 注意顺序,先用旧 Z
        #       (f==0 时旧数据被压没,清零防 0*inf)
        #   self.m = m_new; 再把本 chunk 的 exp(z-m) 累加进 Z / S
        # your code here
        raise NotImplementedError

    def compute(self):
        # 提示: Z<=0 返回 0;否则 log(Z) - S/Z
        # your code here
        raise NotImplementedError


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
    z = (torch.randn(1000, dtype=DTYPE) * 3000).tolist()
    for chunk in (1, 7, 64, 1000):
        se = StreamingEntropy()
        for i in range(0, len(z), chunk):
            se.update(z[i:i + chunk])
        assert math.isclose(se.compute(), entropy(z), rel_tol=1e-9, abs_tol=1e-9)


def test_streaming_increasing_max_rescales():
    se = StreamingEntropy()
    se.update([0.0, 1.0, 2.0])
    se.update([1e4])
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
