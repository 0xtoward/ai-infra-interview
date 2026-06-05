"""
[SOLUTION 参考解] Crash-Resilient LRU (memoization + journal) —— Anthropic A 级真题

带持久化日志的记忆化 LRU:每次操作前写一条**耐久 journal 记录**,崩溃后只剩 journal 的
某个前缀,要能 replay 出和崩前一致的 (内容 + LRU 顺序)。

  key(fn, args, kwargs) = (fn, tuple(args), tuple(sorted(kwargs.items())))   # kwargs 顺序无关
  call(func, *a, **kw): hit → 写 ('HIT', fn, a, kw)、移到 MRU、返回缓存值
                        miss → 算 func(*a,**kw)、存、写 ('PUT', fn, a, kw, value)、超容量淘汰 LRU
  recover(journal_prefix, capacity): 按序 replay。PUT 写入并移 MRU、超容量淘汰;
                        HIT 若 key 在则移 MRU,**不在则忽略**(被淘汰过的不复活)。
"""
from collections import OrderedDict


class PersistentLRU:
    def __init__(self, capacity):
        self.cap = capacity
        self.cache = OrderedDict()     # key -> value;末尾 = MRU
        self.journal = []

    @staticmethod
    def _key(fn_name, args, kwargs):
        return (fn_name, tuple(args), tuple(sorted(kwargs.items())))

    def _evict(self):
        while len(self.cache) > self.cap:
            self.cache.popitem(last=False)     # 弹出最久未用(头部)

    def call(self, func, *args, **kwargs):
        k = self._key(func.__name__, args, kwargs)
        if k in self.cache:
            self.cache.move_to_end(k)          # 命中 → MRU
            self.journal.append(("HIT", func.__name__, args, kwargs))
            return self.cache[k]
        value = func(*args, **kwargs)
        self.cache[k] = value
        self.cache.move_to_end(k)
        self.journal.append(("PUT", func.__name__, args, kwargs, value))
        self._evict()
        return value

    def keys_mru_to_lru(self):
        return list(reversed(self.cache.keys()))

    def snapshot(self):
        # (key, value) 从 MRU 到 LRU —— 用于比对恢复是否一致
        return [(k, self.cache[k]) for k in reversed(self.cache.keys())]

    @classmethod
    def recover(cls, journal_prefix, capacity):
        c = cls(capacity)
        for rec in journal_prefix:
            if rec[0] == "PUT":
                _, fn, args, kwargs, value = rec
                k = cls._key(fn, args, kwargs)
                c.cache[k] = value
                c.cache.move_to_end(k)
                c._evict()
            elif rec[0] == "HIT":
                _, fn, args, kwargs = rec
                k = cls._key(fn, args, kwargs)
                if k in c.cache:
                    c.cache.move_to_end(k)
                # 不在 → 忽略
        c.journal = list(journal_prefix)
        return c


# ── 测试 ──────────────────────────────────────────────────────────────────
def _square(x):
    return x * x


def _add(a, b=0):
    return a + b


def test_key_normalization_kwargs_order():
    c = PersistentLRU(8)
    c.call(_add, 1, b=2)
    calls_before = len(c.journal)
    r = c.call(_add, 1, b=2)               # 同 key → HIT
    assert r == 3
    assert c.journal[-1][0] == "HIT"
    # kwargs 顺序无关:换一种写法仍是同 key(此处只有一个 kwarg,验证 _key 规范化)
    assert PersistentLRU._key("_add", (1,), {"b": 2}) == PersistentLRU._key("_add", (1,), {"b": 2})


def test_capacity_evicts_lru():
    c = PersistentLRU(2)
    c.call(_square, 1); c.call(_square, 2); c.call(_square, 3)   # 1 被淘汰
    keys = [k[1] for k in c.keys_mru_to_lru()]   # tuple(args)
    assert (1,) not in keys
    assert (3,) in keys and (2,) in keys


def test_journal_records():
    c = PersistentLRU(8)
    c.call(_square, 5)
    c.call(_square, 5)
    assert c.journal[0] == ("PUT", "_square", (5,), {}, 25)
    assert c.journal[1] == ("HIT", "_square", (5,), {})


def test_replay_full_matches_live():
    c = PersistentLRU(3)
    for x in [1, 2, 3]:
        c.call(_square, x)
    c.call(_square, 1)          # HIT,刷新 1 为 MRU
    c.call(_square, 4)          # 淘汰 LRU(此时是 2)
    rec = PersistentLRU.recover(c.journal, capacity=3)
    assert rec.snapshot() == c.snapshot()        # 内容 + LRU 顺序都一致


def test_replay_truncated_prefix():
    c = PersistentLRU(3)
    for x in [1, 2, 3, 4, 1, 5]:
        c.call(_square, x)
    k = 4
    # 另起一个只做前 k 次操作的缓存,作为"崩在第 k 步"的真值
    ref = PersistentLRU(3)
    for x in [1, 2, 3, 4][:k]:
        ref.call(_square, x)
    rec = PersistentLRU.recover(c.journal[:k], capacity=3)
    assert rec.snapshot() == ref.snapshot()


def test_hit_to_absent_key_ignored():
    # 手造 journal:cap=1,PUT a → PUT b(淘汰 a) → HIT a(a 已不在,应忽略)
    ka, kb = ("f", (1,), ()), ("f", (2,), ())
    journal = [
        ("PUT", "f", (1,), {}, 11),
        ("PUT", "f", (2,), {}, 22),     # 淘汰 a
        ("HIT", "f", (1,), {}),          # a 不在 → 忽略,不复活
    ]
    rec = PersistentLRU.recover(journal, capacity=1)
    keys = list(rec.cache.keys())
    assert keys == [kb]                  # 只剩 b,a 没被复活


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
