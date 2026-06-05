"""
[SOLUTION 参考解] GPU Credit Ledger (OpenAI 高频题)

按 PracHub 权威 spec:
  add_credit(user, amount, expiry)  —— 加一个独立 lot(批次),各有过期时间
  subtract(user, amount, ts)        —— 在时刻 ts 扣减;最早过期先扣、可跨 lot 部分扣;
                                       若未过期总额 < amount 则整笔失败、不改任何状态(原子)。
  get_balance(user, ts)             —— 时刻 ts 的未过期总额。lot 有效当且仅当 ts < expiry(严格)。

要点: 乱序时间戳(每次操作按自己的 ts 判过期)、subtract(0) 恒成功、相同 expiry 按插入序。
"""


class GPUCreditLedger:
    def __init__(self):
        # user -> list of [amount, expiry, seq]
        self._lots = {}
        self._seq = 0

    def add_credit(self, user, amount, expiry):
        assert amount >= 0
        self._lots.setdefault(user, []).append([amount, expiry, self._seq])
        self._seq += 1

    def _active(self, user, ts):
        # 未过期 lots,按 (expiry, seq) 排序 —— 最早过期先扣、相同 expiry 按插入序
        lots = [lot for lot in self._lots.get(user, []) if ts < lot[1] and lot[0] > 0]
        lots.sort(key=lambda lot: (lot[1], lot[2]))
        return lots

    def get_balance(self, user, ts):
        return sum(lot[0] for lot in self._active(user, ts))

    def subtract(self, user, amount, ts):
        if amount < 0:
            return False
        active = self._active(user, ts)
        total = sum(lot[0] for lot in active)
        if total < amount:
            return False  # 原子: 不够则整笔失败,不改状态
        remaining = amount
        for lot in active:               # active 里是原 list 的引用,改它即改状态
            if remaining <= 0:
                break
            take = min(lot[0], remaining)
            lot[0] -= take
            remaining -= take
        return True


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
    assert g.get_balance("u", ts=10) == 0      # ts == expiry → 已过期
    assert g.subtract("u", 1, ts=10) is False


def test_earliest_expiry_first_and_partial():
    g = GPUCreditLedger()
    g.add_credit("u", 100, expiry=20)
    g.add_credit("u", 100, expiry=10)          # 更早过期
    assert g.subtract("u", 150, ts=5) is True  # 先扣光 expiry=10 的 100,再从 expiry=20 扣 50
    assert g.get_balance("u", ts=5) == 50
    # 剩下的应是 expiry=20 那批的 50:在 ts=15 时 expiry=10 已过期,余额仍 50
    assert g.get_balance("u", ts=15) == 50


def test_insufficient_is_atomic():
    g = GPUCreditLedger()
    g.add_credit("u", 100, expiry=10)
    assert g.subtract("u", 150, ts=5) is False
    assert g.get_balance("u", ts=5) == 100     # 失败不改状态


def test_out_of_order_timestamps():
    g = GPUCreditLedger()
    g.add_credit("u", 100, expiry=10)
    assert g.subtract("u", 40, ts=8) is True    # 后到的 ts
    assert g.get_balance("u", ts=3) == 60       # 更早 ts 查询:消费已发生
    g.add_credit("u", 50, expiry=5)
    assert g.subtract("u", 10, ts=7) is True     # expiry=5 那批对 ts=7 已过期,只能动 expiry=10 那批
    assert g.get_balance("u", ts=4) == 50 + 50   # ts=4: 两批都没过期, 60-10 + 50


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
