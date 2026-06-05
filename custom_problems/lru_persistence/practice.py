"""
[PRACTICE 空模板] Crash-Resilient LRU (memoization + journal) —— Anthropic A 级真题

实现 _key / call / recover(以及 _evict),然后 `python practice.py` 自测。参考解: solution.py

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
        # your code here
        raise NotImplementedError

    def _evict(self):
        # 提示: while len(self.cache) > self.cap: self.cache.popitem(last=False)
        # your code here
        raise NotImplementedError

    def call(self, func, *args, **kwargs):
        # 提示: k=_key(func.__name__,args,kwargs);命中→move_to_end+记 HIT+返回;
        #       未命中→算值+存+move_to_end+记 PUT+_evict。
        # your code here
        raise NotImplementedError

    def keys_mru_to_lru(self):
        return list(reversed(self.cache.keys()))

    def snapshot(self):
        return [(k, self.cache[k]) for k in reversed(self.cache.keys())]

    @classmethod
    def recover(cls, journal_prefix, capacity):
        # 提示: 新建 cls(capacity);按序遍历记录:
        #   PUT → cache[k]=value; move_to_end; _evict()
        #   HIT → 若 k in cache: move_to_end; 否则忽略
        # your code here
        raise NotImplementedError


# ── 测试 ──────────────────────────────────────────────────────────────────
def _square(x):
    return x * x


def _add(a, b=0):
    return a + b


def test_key_normalization_kwargs_order():
    c = PersistentLRU(8)
    c.call(_add, 1, b=2)
    r = c.call(_add, 1, b=2)
    assert r == 3
    assert c.journal[-1][0] == "HIT"
    assert PersistentLRU._key("_add", (1,), {"b": 2}) == PersistentLRU._key("_add", (1,), {"b": 2})


def test_capacity_evicts_lru():
    c = PersistentLRU(2)
    c.call(_square, 1); c.call(_square, 2); c.call(_square, 3)
    keys = [k[1] for k in c.keys_mru_to_lru()]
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
    c.call(_square, 1)
    c.call(_square, 4)
    rec = PersistentLRU.recover(c.journal, capacity=3)
    assert rec.snapshot() == c.snapshot()


def test_replay_truncated_prefix():
    c = PersistentLRU(3)
    for x in [1, 2, 3, 4, 1, 5]:
        c.call(_square, x)
    k = 4
    ref = PersistentLRU(3)
    for x in [1, 2, 3, 4][:k]:
        ref.call(_square, x)
    rec = PersistentLRU.recover(c.journal[:k], capacity=3)
    assert rec.snapshot() == ref.snapshot()


def test_hit_to_absent_key_ignored():
    kb = ("f", (2,), ())
    journal = [
        ("PUT", "f", (1,), {}, 11),
        ("PUT", "f", (2,), {}, 22),
        ("HIT", "f", (1,), {}),
    ]
    rec = PersistentLRU.recover(journal, capacity=1)
    keys = list(rec.cache.keys())
    assert keys == [kb]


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
