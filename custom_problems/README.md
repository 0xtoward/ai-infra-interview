# 自定题 / 真题 · practice ↔ solution 分离

每题 **练习(空模板 / 埋雷)** 与 **参考解** 分开。统一面板 `🧩 GPT Code` 里按分类列出,点卡进详情子页:
练习/参考解切换、在 Cursor 打开、只读预览、Run 跑测。下面是直接命令行跑法(`PY=.venv/bin/python`)。

## 自写 · 作业(4)

| 题 | practice | solution | 验证 |
|---|---|---|---|
| MatMul fwd/bwd | `matmul/practice.py` | `../matmul_backward.py` | `PY matmul/practice.py` → 5/5 |
| Stable Entropy | `entropy/practice.py` | `../entropy_logits.py` | `PY entropy/practice.py` → 7/7 |
| MiniGPT + KV Cache | `kv_cache/practice.py` | `../llm_efficiency/kv_cache/kv_cache.py` | `PYTHONPATH=llm_efficiency PY -m pytest llm_efficiency/tests/test_kv_cache.py` → 21/21 |
| LoRA | `../llm_efficiency/lora/lora.py`(5 空) | `lora/solution.py` | 填回 lora.py 后 `pytest llm_efficiency/tests/test_lora.py` → 33/33 |

## OpenAI · 系统题(1)

| 题 | practice | solution | 验证 |
|---|---|---|---|
| **GPU Credit Ledger** | `gpu_credit/practice.py`(空) | `gpu_credit/solution.py` | `PY gpu_credit/practice.py` → 8/8 |

`add_credit/subtract/get_balance`;最早过期先扣、跨 lot 部分扣、subtract 原子全或无、严格 `ts<expiry`、乱序时间戳。
依据 PracHub 权威 spec(非 1P3A 单池简版)。

## Anthropic · LRU(2)

| 题 | practice | solution | 验证 |
|---|---|---|---|
| **Debug LRU** | `lru_debug/buggy.py`(埋雷) | `lru_debug/fixed.py` | `PY lru_debug/buggy.py` → 5/6,修好 get 的 move-to-front → 6/6 |
| **Crash-Resilient LRU** | `lru_persistence/practice.py`(空) | `lru_persistence/solution.py` | `PY lru_persistence/practice.py` → 6/6 |

Crash-Resilient: 记忆化 LRU + journal(PUT/HIT)、key=`(fn,args,sorted(kwargs))`、崩溃后 replay 前缀恢复内容+LRU序、HIT 指向缺失 key 则忽略。

## GPT 埋雷 debug(6)

从 `../llm_efficiency/mingpt/model.py` fork 紧凑单文件,每题植入**一处**经典 bug;practice=`buggy.py`(红)、solution=`fixed.py`(绿)。
**具体 bug 不写在题面/注释里 —— 自己 debug**:`PY debug_gpt/<folder>/buggy.py` 跑出红的那条 = 症状,改最少代码到全绿;卡住了再看对应 `fixed.py`(那里才解释)。

| folder | 组件 | 测试 oracle |
|---|---|---|
| `attn_1` `attn_2` `attn_3` | 多头自注意力 | `F.scaled_dot_product_attention(is_causal)` + 因果性 property |
| `loss_1` `loss_2` | 语言模型 loss | `F.cross_entropy` + 构造 logits 的 property |
| `gen_1` | 采样 generate | 贪心 + top_k 应 = 全局 argmax |

> oracle 全是 **PyTorch 官方** `torch.nn.functional`(不是 HF transformers);minGPT 本身是 GPT-2 的忠实重写。

> 来源(多源核实): GPU Credit — 1Point3Acres / PracHub / ShowOffer;Anthropic LRU — PracHub / 1Point3Acres;
> Transformer debug — PracHub `diagnose-transformer-training-and-inference-bugs` / 1Point3Acres。
