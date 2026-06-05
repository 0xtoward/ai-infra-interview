"""
[FIXED 参考解] LRU Cache (HashMap + 双向链表),O(1) get/put

练习版是 buggy.py —— 里面植入了 1 个经典 bug,跑测试会有一项红,定位并修好它。
本文件是改对后的样子。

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
        self.map = {}                      # key -> _Node
        self.head = _Node()                # MRU 哨兵
        self.tail = _Node()                # LRU 哨兵
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev

    def _add_front(self, node):            # 插到 head 之后 = MRU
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
        self._move_to_front(node)          # 刷新近用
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
        if len(self.map) > self.cap:       # 淘汰 LRU(尾部哨兵前一个)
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
    c.put(1, 1); c.put(2, 2); c.put(3, 3)      # 1 最久未用 → 淘汰
    assert c.get(1) is None
    assert c.get(2) == 2 and c.get(3) == 3


def test_get_refreshes_recency():
    c = LRUCache(2)
    c.put(1, 1); c.put(2, 2)
    assert c.get(1) == 1                          # 刷新 1 为 MRU
    c.put(3, 3)                                   # 该淘汰 2(不是 1)
    assert c.get(1) == 1
    assert c.get(2) is None


def test_update_existing_moves_to_front():
    c = LRUCache(2)
    c.put(1, 1); c.put(2, 2)
    c.put(1, 100)                                 # 更新 1 → 1 变 MRU
    assert c.get(1) == 100
    c.put(3, 3)                                   # 淘汰 2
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
