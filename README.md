# OpenAI 风格面试题 · 本地做题环境 + 统一面板

Mac (Apple Silicon, arm64) 单独做题环境。**一个 venv 做所有题;torch 复用本机已下载的二进制,零下载。**
所有题汇进一个 Web 面板:TorchCode 刷题 IDE、自定题(练习/参考解分离)、KV Cache benchmark,一键跑测看进度。

## 🚀 快速开始

```bash
./start.sh          # 一条命令: 后端 FastAPI(:8000) + 前端 Next.js(:3000),Ctrl+C 全停
# 浏览器开 http://localhost:3000
```
开机后只需这一条。想更顺手,在 `~/.zshrc` 加 `alias panel='/Users/ql/cursor/interview/start.sh'`,以后敲 `panel`。

面板两个 tab:
- **Dashboard** —— TorchCode 进度热力图 + 「作业与自写题」卡片(点开进详情子页)+ KV Cache benchmark 表。
- **TorchCode IDE** —— 40 题的 Monaco 编辑器,选题后顶部 `练习 / 参考解` 切换,`Run Tests` 后端实判。

> 首次启动前需装好前端依赖(见下「环境 · 复刻」)。后端 `fastapi/uvicorn` 已在 venv 里。

## 环境

做题 venv:`./.venv`(Python 3.12)—— torch 2.11.0 · numpy · transformers · pytest · torch_judge · fastapi/uvicorn,MPS 可用。

### 为什么能复用已下载的 torch(零下载)
pip/uv 装包只认两个来源:**网络** 或 **uv 自己的缓存** `~/.cache/uv`。它**不会**去别的 venv 借已装好的包 —— 所以 torch 虽然以二进制躺在别的 venv 里,`uv sync` 也看不见、会重下。但本机用 uv 装过 torch,二进制就在那个 cache 里;新 venv 装**同版本**时直接从 cache 复用,`--offline` 可强制只用缓存、绝不联网。在 APFS 上走 copy-on-write(不是硬链接),与其他 venv 共享物理数据块,不重复占磁盘。

### 复刻 / 重建
```bash
uv venv .venv --python 3.12
uv pip install --offline torch==2.11.0 numpy transformers   # 全部命中本地 cache,零下载
uv pip install pytest -e TorchCode                          # pytest 很小;torch_judge 本地构建
uv pip install fastapi uvicorn pydantic                     # 面板后端
uv pip install socksio                                      # 💬 GPT-2 页下载 HF 权重:本机走 SOCKS 代理时 httpx 需要它
npm --prefix TorchCode/web install                          # 面板前端(Next.js 16, 一次即可)
```
> cache 现有 torch 2.11.0 / 2.12.0;装其它版本才会触发下载。
> `TorchCode/web/next.config.ts` 里 `turbopack.root` 已钉死到 web 目录 —— 否则仓库根若有别的 `package-lock.json`(如误装的 codeburn),Next 16 会误判工作区根、报 `Can't resolve 'tailwindcss'`。

## 题目分类

### A) TorchCode —— 40 题平台(judge 自动判,GPU not required)
题在 `TorchCode/templates/`(`01_relu` … `09_causal_attention` … `24_rope` … `25_flash_attention` … `28_moe`),参考解在 `TorchCode/solutions/`。
- **面板玩法(推荐)**:`TorchCode IDE` tab → 选题 → 右侧空模板写 → `Run Tests` 判 → 卡住点 `参考解` 对照。
- **纯 `.py` 玩法**:定义同名函数,调 `check("task")`,它从命名空间抓函数判:
  ```python
  from torch_judge import check
  def relu(x): return x * (x > 0)     # 不用 torch.relu/clamp
  check("relu")                       # ✅ 4/4
  ```
- judge API:`check(task) / hint(task) / status() / tasks / progress`。面板进度已显 **6/40**(relu 之前单独解 + 5 道硬题);后 5 道的解在 `TorchCode/my_solutions.py`(rmsnorm/rope/gqa/gpt2_block/flash_attention)。

### B) 自定题 —— 4 题,练习 / 参考解分离
面板「作业与自写题」点卡片进**详情子页**,练习(空模板)与参考解并排,各自「在 Cursor 打开」+ 只读预览。文件:

| 题 | practice(自己写) | solution(参考) | 验证 → |
|---|---|---|---|
| MatMul fwd/bwd | `custom_problems/matmul/practice.py` | `matmul_backward.py` | `python custom_problems/matmul/practice.py` → 5/5 |
| Stable Entropy | `custom_problems/entropy/practice.py` | `entropy_logits.py` | `python custom_problems/entropy/practice.py` → 7/7 |
| MiniGPT + KV Cache | `custom_problems/kv_cache/practice.py` | `llm_efficiency/kv_cache/kv_cache.py` | `PYTHONPATH=llm_efficiency pytest llm_efficiency/tests/test_kv_cache.py` → 21/21 |
| LoRA (minGPT) | `llm_efficiency/lora/lora.py`(带 5 个空)| `custom_problems/lora/solution.py` | `PYTHONPATH=llm_efficiency pytest llm_efficiency/tests/test_lora.py` → 33/33 |

细节见 `custom_problems/README.md`。matmul/entropy/kv_cache 的 practice 是从已解文件抠空;lora 反过来,practice 是原作业空模板,solution 是补出来的答案。

## 不开面板也能跑(CLI 速查)
```bash
./run.sh                                                              # 自写两题: matmul + entropy
PYTHONPATH=llm_efficiency .venv/bin/python -m pytest llm_efficiency/tests/test_kv_cache.py -v   # KV Cache 21/21
PYTHONPATH=llm_efficiency .venv/bin/python -m pytest llm_efficiency/tests/test_lora.py -q        # LoRA 33/33
PYTHONPATH=TorchCode .venv/bin/python TorchCode/my_solutions.py       # 5 道硬题自解(check 全绿)
```

## Mac 注意
- **没有 CUDA**(macOS 不支持 N 卡);这些题考张量逻辑/算法,CPU/MPS 即可,设备自动选 MPS。
- **数值校验固定 CPU + float64**(MPS 不支持 float64)。

## 致谢 / Credits

本仓库在两个开源项目的基础上扩展(已 vendor 进来,非 submodule):
- **TorchCode** — 刷题平台 + 判题引擎 + Web IDE,改自 [duoan/TorchCode](https://github.com/duoan/TorchCode)。在其上加了:统一面板(Dashboard / GPT Code / GPT-2 playground)、自定题与 debug 埋雷题、以及 `⭐ DeepSeek-V4` 置顶组(MLA / DSA lightning-indexer / DeepSeek-MoE gating,对齐 DeepSeek 官方开源)。
- **llm_efficiency** — MiniGPT + KV Cache / LoRA 作业骨架,改自 [dataflowr/llm_efficiency](https://github.com/dataflowr/llm_efficiency)。

DeepSeek 系列题面向 [deepseek-ai/DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3)(MLA / MoE gating)与 DeepSeek-V3.2 DSA(lightning indexer)的官方实现/论文核对。
