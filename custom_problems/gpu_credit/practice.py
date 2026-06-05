"""
[PRACTICE 空模板] GPU Credit Ledger (OpenAI 高频题)

实现三个方法,然后 `python practice.py` 自测(测试在本文件内)。参考解: solution.py

  add_credit(user, amount, expiry)  —— 加一个独立 lot(批次),各有过期时间
  subtract(user, amount, ts)        —— 时刻 ts 扣减;**最早过期先扣、可跨 lot 部分扣**;
                                       未过期总额 < amount 则**整笔失败、不改任何状态**(原子)。返回 True/False。
  get_balance(user, ts)             —— 时刻 ts 的未过期总额。lot 有效 iff `ts < expiry`(严格)。

注意: 乱序时间戳(按每次操作的 ts 判过期)、subtract(0) 恒成功、相同 expiry 按插入序。
"""


class GPUCreditLedger:
    def __init__(self):
        # 提示: 可用 user -> list of [amount, expiry, seq];seq 记插入序做 tie-break
        # your code here
        ...

    def add_credit(self, user, amount, expiry):
        # your code here
        raise NotImplementedError

    def get_balance(self, user, ts):
        # 提示: 累加 ts < expiry 且未扣光的 lot
        # your code here
        raise NotImplementedError

    def subtract(self, user, amount, ts):
        # 提示: 先取未过期 lot 按 (expiry, seq) 排序;算总可用;
        #       不够(或 amount<0)返回 False 且不改状态;否则从最早过期的 lot 依次扣、可部分扣。
        # your code here
        raise NotImplementedError


# ── 测试 ──────────────────────────────────────────────────────────────────
def test_basic_add_use_balance():
    g = GPUCreditLedger()
    g.add_credit("u", 100, expiry=10)
    assert g.get_balance("u", ts=5) == 100
    assert g.subtract("u", 30, ts=5) is True
    assert g.get_balance("u", ts=5) == 70


def test_strict_expiry_boundary():
    g = GPUCreditLedger()
    g.add_credit("u", 100, expiry=10)
    assert g.get_balance("u", ts=9) == 100
    assert g.get_balance("u", ts=10) == 0
    assert g.subtract("u", 1, ts=10) is False


def test_earliest_expiry_first_and_partial():
    g = GPUCreditLedger()
    g.add_credit("u", 100, expiry=20)
    g.add_credit("u", 100, expiry=10)
    assert g.subtract("u", 150, ts=5) is True
    assert g.get_balance("u", ts=5) == 50
    assert g.get_balance("u", ts=15) == 50


def test_insufficient_is_atomic():
    g = GPUCreditLedger()
    g.add_credit("u", 100, expiry=10)
    assert g.subtract("u", 150, ts=5) is False
    assert g.get_balance("u", ts=5) == 100


def test_out_of_order_timestamps():
    g = GPUCreditLedger()
    g.add_credit("u", 100, expiry=10)
    assert g.subtract("u", 40, ts=8) is True
    assert g.get_balance("u", ts=3) == 60
    g.add_credit("u", 50, expiry=5)
    assert g.subtract("u", 10, ts=7) is True
    assert g.get_balance("u", ts=4) == 50 + 50


def test_subtract_zero_always_ok():
    g = GPUCreditLedger()
    assert g.subtract("nobody", 0, ts=0) is True
    g.add_credit("u", 10, expiry=5)
    assert g.subtract("u", 0, ts=100) is True
    assert g.get_balance("u", ts=1) == 10


def test_multi_user_isolated():
    g = GPUCreditLedger()
    g.add_credit("a", 100, expiry=10)
    g.add_credit("b", 50, expiry=10)
    assert g.subtract("a", 80, ts=1) is True
    assert g.get_balance("a", ts=1) == 20
    assert g.get_balance("b", ts=1) == 50


def test_same_expiry_insertion_order():
    g = GPUCreditLedger()
    g.add_credit("u", 50, expiry=10)
    g.add_credit("u", 50, expiry=10)
    assert g.subtract("u", 60, ts=1) is True
    assert g.get_balance("u", ts=1) == 40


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
