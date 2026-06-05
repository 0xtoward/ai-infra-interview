"""
OpenAI 面试题:Matrix Multiplication Forward + Backward (autograd-style)

题面口径(1Point3Acres):
  - 前向:C = A @ B
  - 反向:给定上游梯度 dC = dL/dC,返回
        dA = dL/dA = dC @ B^T
        dB = dL/dB = A^T @ dC
  - 用 PyTorch tensor ops 实现;用 autograd 或有限差分(finite-difference)做数值校验;
    注意 shape / dtype / device 要保持一致。

本地 harness:无需 pytest,直接 `python matmul_backward.py`;
若已装 pytest,也能被 `pytest` 自动发现(函数名 test_*)。
所有数值校验跑在 CPU + float64(MPS 不支持 float64)。
"""
import torch

torch.manual_seed(0)
DEVICE = "cpu"          # 校验用 CPU+float64;Apple MPS 不支持 float64
DTYPE = torch.float64


def matmul_forward_backward(A, B, dC):
    """面试要手写的核心函数,返回 (C, dA, dB)。
    transpose(-1, -2) 而非 .T,可同时兼容 2D 与带 batch 维的输入。"""
    C = A @ B
    dA = dC @ B.transpose(-1, -2)
    dB = A.transpose(-1, -2) @ dC
    return C, dA, dB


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
    # oracle:标量 L = <dC, C> 的 autograd 梯度恰好就是 dA / dB
    (C * dC).sum().backward()
    assert torch.allclose(dA, A.grad, atol=1e-10)
    assert torch.allclose(dB, B.grad, atol=1e-10)


def test_backward_matches_finite_difference():
    # 不依赖 autograd,纯中心差分验证解析梯度 dA
    A, B, dC = _rand(4, 3), _rand(3, 5), _rand(4, 5)
    _, dA, _ = matmul_forward_backward(A, B, dC)

    def loss(a):                       # L(A) = <dC, A @ B>,其 dL/dA == dA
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
    # 追问:带 batch 维 (B,T,K)@(B,K,N);transpose 最后两维即可
    A, B, dC = _rand(8, 4, 3), _rand(8, 3, 5), _rand(8, 4, 5)
    A_ = A.clone().requires_grad_(True)
    B_ = B.clone().requires_grad_(True)
    _, dA, dB = matmul_forward_backward(A, B, dC)
    (torch.matmul(A_, B_) * dC).sum().backward()
    assert torch.allclose(dA, A_.grad, atol=1e-10)
    assert torch.allclose(dB, B_.grad, atol=1e-10)


# ---- 极简自带 runner:无 pytest 也能跑 ----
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
