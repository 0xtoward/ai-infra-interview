"""
[PRACTICE / BUGGY] Debug 这个 LRU Cache (Anthropic 题面级)

这个 HashMap + 双向链表的 LRU 有**一处 bug**。跑 `python buggy.py`,会有一项测试红。
定位并修好它(改最少的代码),让 6 项全绿。参考解(改对后): fixed.py

不变量:
  · get 命中要把该 key 移到 MRU(刷新近用);miss 返回 None
  · put 新 key 插到 MRU;put 已存在 key 更新值并移到 MRU
  · 超容量淘汰 LRU(尾部);capacity=0 时什么都不存
"""


class _Node:
    __slots__ = ("key", "val", "prev", "next")

    def __init__(self, key=None, val=None):
        self.key = key
        self.val = val
        self.prev = None
        self.next = None


class LRUCache:
    def __init__(self, capacity):
        self.cap = capacity
        self.map = {}
        self.head = _Node()                # MRU 哨兵
        self.tail = _Node()                # LRU 哨兵
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev

    def _add_front(self, node):
        node.next = self.head.next
        node.prev = self.head
        self.head.next.prev = node
        self.head.next = node

    def _move_to_front(self, node):
        self._remove(node)
        self._add_front(node)

    def get(self, key):
        node = self.map.get(key)
        if node is None:
            return None
        # BUG: 命中后忘了把 node 移到 MRU,导致 get 不刷新近用 → 该留的被淘汰
        return node.val

    def put(self, key, value):
        if self.cap <= 0:
            return
        node = self.map.get(key)
        if node is not None:
            node.val = value
            self._move_to_front(node)
            return
        node = _Node(key, value)
        self.map[key] = node
        self._add_front(node)
        if len(self.map) > self.cap:
            lru = self.tail.prev
            self._remove(lru)
            del self.map[lru.key]


# ── 测试(property,无需外部 oracle) ─────────────────────────────────────────
def test_basic_put_get():
    c = LRUCache(2)
    c.put(1, 10)
    assert c.get(1) == 10
    assert c.get(99) is None


def test_capacity_evicts_lru():
    c = LRUCache(2)
    c.put(1, 1); c.put(2, 2); c.put(3, 3)
    assert c.get(1) is None
    assert c.get(2) == 2 and c.get(3) == 3


def test_get_refreshes_recency():
    c = LRUCache(2)
    c.put(1, 1); c.put(2, 2)
    assert c.get(1) == 1
    c.put(3, 3)
    assert c.get(1) == 1
    assert c.get(2) is None


def test_update_existing_moves_to_front():
    c = LRUCache(2)
    c.put(1, 1); c.put(2, 2)
    c.put(1, 100)
    assert c.get(1) == 100
    c.put(3, 3)
    assert c.get(2) is None
    assert c.get(1) == 100 and c.get(3) == 3


def test_capacity_one():
    c = LRUCache(1)
    c.put(1, 1); c.put(2, 2)
    assert c.get(1) is None and c.get(2) == 2


def test_capacity_zero():
    c = LRUCache(0)
    c.put(1, 1)
    assert c.get(1) is None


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
