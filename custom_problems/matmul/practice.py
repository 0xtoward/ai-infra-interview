"""
[PRACTICE 空模板] MatMul Forward + Backward (autograd-style)

把 matmul_forward_backward 实现出来,然后 `python practice.py` 自测(测试就在本文件内)。
参考解: ../../matmul_backward.py

题面口径:
  - 前向: C = A @ B
  - 反向: 给定上游梯度 dC = dL/dC,返回
        dA = dL/dA = dC @ B^T
        dB = dL/dB = A^T @ dC
  - 注意 shape / dtype / device 一致;校验跑 CPU + float64(MPS 不支持 float64)。
"""
import torch

torch.manual_seed(0)
DEVICE = "cpu"
DTYPE = torch.float64


def matmul_forward_backward(A, B, dC):
    """返回 (C, dA, dB)。
    提示: 用 transpose(-1, -2) 而非 .T,可同时兼容 2D 与带 batch 维的输入。"""
    # ─────────────────────────────────────────────
    # your code here
    #   C  = ?
    #   dA = ?   # dC @ B^T
    #   dB = ?   # A^T @ dC
    # ─────────────────────────────────────────────
    raise NotImplementedError("实现 matmul_forward_backward,返回 (C, dA, dB)")


def _rand(*shape):
    return torch.randn(*shape, dtype=DTYPE, device=DEVICE)


def test_forward_equals_matmul():
    A, B, dC = _rand(4, 3), _rand(3, 5), _rand(4, 5)
    C, _, _ = matmul_forward_backward(A, B, dC)
    assert torch.allclose(C, A @ B)


def test_backward_matches_autograd():
    A = _rand(4, 3).requires_grad_(True)
    B = _rand(3, 5).requires_grad_(True)
    dC = _rand(4, 5)
    C, dA, dB = matmul_forward_backward(A, B, dC)
    (C * dC).sum().backward()
    assert torch.allclose(dA, A.grad, atol=1e-10)
    assert torch.allclose(dB, B.grad, atol=1e-10)


def test_backward_matches_finite_difference():
    A, B, dC = _rand(4, 3), _rand(3, 5), _rand(4, 5)
    _, dA, _ = matmul_forward_backward(A, B, dC)

    def loss(a):
        return (dC * (a @ B)).sum()

    eps = 1e-6
    num = torch.zeros_like(A)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            Ap, Am = A.clone(), A.clone()
            Ap[i, j] += eps
            Am[i, j] -= eps
            num[i, j] = (loss(Ap) - loss(Am)) / (2 * eps)
    assert torch.allclose(dA, num, atol=1e-6, rtol=1e-5)


def test_shape_dtype_device_preserved():
    A, B, dC = _rand(7, 2), _rand(2, 9), _rand(7, 9)
    C, dA, dB = matmul_forward_backward(A, B, dC)
    assert C.shape == (7, 9) and dA.shape == A.shape and dB.shape == B.shape
    for t in (C, dA, dB):
        assert t.dtype == DTYPE and t.device.type == DEVICE


def test_batched_matmul():
    A, B, dC = _rand(8, 4, 3), _rand(8, 3, 5), _rand(8, 4, 5)
    A_ = A.clone().requires_grad_(True)
    B_ = B.clone().requires_grad_(True)
    _, dA, dB = matmul_forward_backward(A, B, dC)
    (torch.matmul(A_, B_) * dC).sum().backward()
    assert torch.allclose(dA, A_.grad, atol=1e-10)
    assert torch.allclose(dB, B_.grad, atol=1e-10)


# ---- 自带 runner ----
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
