from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import sys
import os
import re
import json
import time
import subprocess
from pathlib import Path

# Add the root directory to PYTHONPATH so we can import torch_judge
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from torch_judge.tasks import TASKS, get_task
from torch_judge.web_engine import execute_code
from api.parser import get_all_templates

app = FastAPI(title="TorchCode UI Backend")

# Allow CORS for local frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load templates on startup
TEMPLATES = get_all_templates()

class SubmitRequest(BaseModel):
    code: str

@app.get("/api/tasks")
def list_tasks():
    tasks_list = []
    for task_id, task_data in TASKS.items():
        tasks_list.append({
            "id": task_id,
            "title": task_data["title"],
            "difficulty": task_data.get("difficulty", "Unknown"),
            "group": task_data.get("group"),
        })
    return tasks_list

@app.get("/api/tasks/{task_id}")
def get_task_details(task_id: str):
    task = get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
        
    template = TEMPLATES.get(task_id, {})
    return {
        "id": task_id,
        "title": task["title"],
        "difficulty": task.get("difficulty", "Unknown"),
        "hint": task.get("hint", ""),
        "description": template.get("description", "Description not found."),
        "initial_code": template.get("initial_code", "# Write your code here.")
    }

@app.post("/api/submit/{task_id}")
def submit_code(task_id: str, request: SubmitRequest):
    result = execute_code(task_id, request.code)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Unified dashboard: progress + the non-TorchCode assets (kv_cache / matmul /
# entropy / lora) + the KV-cache benchmark. These live in the parent repo, so
# we shell out to the project's venv to run their existing test harnesses.
# ─────────────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parents[2]          # .../interview
TORCHCODE_DIR = Path(__file__).resolve().parents[1]      # .../interview/TorchCode
VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
PROGRESS_PATH = TORCHCODE_DIR / "data" / "progress.json"
BENCHMARK_PATH = REPO_ROOT / "llm_efficiency" / "kv_cache" / "benchmark_results.txt"

# Each asset: how to run it, what to expect, and a one-liner for the card.
# argv 默认跑 practice 文件(未做时红,和 lora 一致);self-contained .py 用其内置 runner。
ASSETS = {
    "kv_cache": {
        "id": "kv_cache",
        "title": "MiniGPT + KV Cache",
        "tag": "llm_efficiency",
        "category": "自写 · 作业",
        "blurb": "Prefill + 单步解码;cached 输出与 non-cached baseline 逐 token 相等。",
        "expected": "21/21",
        "practice": "custom_problems/kv_cache/practice.py",
        "solution": "llm_efficiency/kv_cache/kv_cache.py",
        "argv": ["-m", "pytest", "llm_efficiency/tests/test_kv_cache.py", "-q"],
        "env": {"PYTHONPATH": "llm_efficiency"},
    },
    "matmul": {
        "id": "matmul",
        "title": "MatMul fwd/bwd",
        "tag": "self-written",
        "category": "自写 · 作业",
        "blurb": "dA=dC·Bᵀ, dB=Aᵀ·dC;autograd + 有限差分校验,含 batch 维。",
        "expected": "5/5",
        "practice": "custom_problems/matmul/practice.py",
        "solution": "matmul_backward.py",
        "argv": ["matmul_backward.py"],
        "env": {},
    },
    "entropy": {
        "id": "entropy",
        "title": "Stable Entropy",
        "tag": "self-written",
        "category": "自写 · 作业",
        "blurb": "H=logZ−S/Z;O(1) 流式 + running-max rescale,数值稳定。",
        "expected": "7/7",
        "practice": "custom_problems/entropy/practice.py",
        "solution": "entropy_logits.py",
        "argv": ["entropy_logits.py"],
        "env": {},
    },
    "lora": {
        "id": "lora",
        "title": "LoRA (Part 2 作业)",
        "tag": "llm_efficiency",
        "category": "自写 · 作业",
        "blurb": "低秩适配 W+BA;排序任务上验证微调。practice 带 5 个空,solution 已验证 33/33。",
        "expected": "33/33",
        "practice": "llm_efficiency/lora/lora.py",
        "solution": "custom_problems/lora/solution.py",
        "argv": ["-m", "pytest", "llm_efficiency/tests/test_lora.py", "-q"],
        "env": {"PYTHONPATH": "llm_efficiency"},
    },
    "gpu_credit": {
        "id": "gpu_credit",
        "title": "GPU Credit Ledger",
        "tag": "openai",
        "category": "OpenAI · 系统题",
        "blurb": "时间额度+过期;最早过期先扣、跨 lot 部分扣、subtract 原子全或无、严格 ts<expiry、乱序时间戳。",
        "expected": "8/8",
        "practice": "custom_problems/gpu_credit/practice.py",
        "solution": "custom_problems/gpu_credit/solution.py",
        "argv": ["custom_problems/gpu_credit/practice.py"],
        "env": {},
    },
    "lru_debug": {
        "id": "lru_debug",
        "title": "Debug LRU (HashMap+双链)",
        "tag": "anthropic",
        "category": "Anthropic · LRU",
        "blurb": "HashMap+双向链表 LRU,藏了 1 个经典 bug(get 命中没 move-to-front);定位并修。",
        "expected": "6/6",
        "practice": "custom_problems/lru_debug/buggy.py",
        "solution": "custom_problems/lru_debug/fixed.py",
        "argv": ["custom_problems/lru_debug/buggy.py"],
        "env": {},
    },
    "lru_persistence": {
        "id": "lru_persistence",
        "title": "Crash-Resilient LRU",
        "tag": "anthropic",
        "category": "Anthropic · LRU",
        "blurb": "记忆化 LRU + journal;PUT/HIT 记录、崩溃后 replay 前缀恢复内容与 LRU 顺序、HIT 缺失则忽略。",
        "expected": "6/6",
        "practice": "custom_problems/lru_persistence/practice.py",
        "solution": "custom_problems/lru_persistence/solution.py",
        "argv": ["custom_problems/lru_persistence/practice.py"],
        "env": {},
    },
}

# 6 道 GPT 埋雷 debug —— 每题 fork minGPT 植入 1 个经典 bug;practice=buggy(红), solution=fixed(绿)
# 标题/blurb 只给"组件",不暴露具体 bug(让候选人自己 debug);答案在 fixed.py。
_DEBUG_GPT = [
    ("attn_1", "debug · 自注意力 ①", "多头自注意力里藏了一处 bug。跑测试有红 —— 自己定位并修到 2 项全绿。"),
    ("attn_2", "debug · 自注意力 ②", "多头自注意力里藏了一处 bug。跑测试有红 —— 自己定位并修到 2 项全绿。"),
    ("attn_3", "debug · 自注意力 ③", "多头自注意力里藏了一处 bug。跑测试有红 —— 自己定位并修到 2 项全绿。"),
    ("loss_1", "debug · LM 损失 ①", "语言模型的 loss 里藏了一处 bug。跑测试有红 —— 自己定位并修到 2 项全绿。"),
    ("loss_2", "debug · LM 损失 ②", "语言模型的 loss 里藏了一处 bug。跑测试有红 —— 自己定位并修到 2 项全绿。"),
    ("gen_1", "debug · 采样 generate", "generate 的采样里藏了一处 bug。跑测试有红 —— 自己定位并修到 2 项全绿。"),
]
for _name, _title, _blurb in _DEBUG_GPT:
    ASSETS[f"debug_{_name}"] = {
        "id": f"debug_{_name}",
        "title": _title,
        "tag": "openai · debug",
        "category": "GPT 埋雷 debug",
        "blurb": _blurb,
        "expected": "2/2",
        "practice": f"custom_problems/debug_gpt/{_name}/buggy.py",
        "solution": f"custom_problems/debug_gpt/{_name}/fixed.py",
        "argv": [f"custom_problems/debug_gpt/{_name}/buggy.py"],
        "env": {},
    }


def _parse_counts(text: str) -> dict:
    """Extract passed/total from either pytest ('N passed') or the self-written
    runners ('N/M passed')."""
    m = re.search(r"(\d+)\s*/\s*(\d+)\s+passed", text)
    if m:
        return {"passed": int(m.group(1)), "total": int(m.group(2))}
    passed = failed = errors = 0
    if (mm := re.search(r"(\d+)\s+passed", text)):
        passed = int(mm.group(1))
    if (mm := re.search(r"(\d+)\s+failed", text)):
        failed = int(mm.group(1))
    if (mm := re.search(r"(\d+)\s+error", text)):
        errors = int(mm.group(1))
    total = passed + failed + errors
    return {"passed": passed, "total": total} if total else {"passed": None, "total": None}


@app.get("/api/progress")
def get_progress():
    """TorchCode solved/attempted status from the judge's progress.json, joined
    with the full task list so the dashboard can show solved / total."""
    data = {}
    if PROGRESS_PATH.exists():
        try:
            data = json.loads(PROGRESS_PATH.read_text())
        except Exception:
            data = {}
    tasks = []
    solved = 0
    for task_id, task in TASKS.items():
        status = data.get(task_id, {}).get("status", "todo")
        if status == "solved":
            solved += 1
        tasks.append({
            "id": task_id,
            "title": task["title"],
            "difficulty": task.get("difficulty", "Unknown"),
            "status": status,
        })
    return {"solved": solved, "total": len(tasks), "tasks": tasks}


@app.get("/api/assets")
def list_assets():
    out = []
    for a in ASSETS.values():
        item = {k: v for k, v in a.items() if k not in ("argv", "env", "practice", "solution")}
        for kind in ("practice", "solution"):
            rel = a.get(kind)
            item[kind] = {"rel": rel, "abs": str(REPO_ROOT / rel)} if rel else None
        out.append(item)
    return out


@app.get("/api/file")
def get_file(path: str):
    """Read a repo file for read-only preview. Sandboxed to REPO_ROOT."""
    try:
        target = (REPO_ROOT / path).resolve()
        target.relative_to(REPO_ROOT.resolve())
    except (ValueError, OSError):
        raise HTTPException(status_code=400, detail="Invalid path")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    try:
        content = target.read_text()
    except Exception:
        raise HTTPException(status_code=400, detail="Cannot read file")
    return {"path": path, "content": content[:60000]}


@app.post("/api/run/{asset_id}")
def run_asset(asset_id: str):
    asset = ASSETS.get(asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="Unknown asset")

    env = dict(os.environ)
    env.update(asset["env"])
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(VENV_PY), *asset["argv"]],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=420,
        )
    except subprocess.TimeoutExpired:
        return {"id": asset_id, "success": False, "timed_out": True,
                "passed": None, "total": None, "duration_ms": (time.perf_counter() - t0) * 1000,
                "stdout": "", "stderr": "Timed out after 420s."}

    combined = proc.stdout + "\n" + proc.stderr
    counts = _parse_counts(combined)
    return {
        "id": asset_id,
        "success": proc.returncode == 0,
        "returncode": proc.returncode,
        "passed": counts["passed"],
        "total": counts["total"],
        "duration_ms": (time.perf_counter() - t0) * 1000,
        "stdout": proc.stdout[-12000:],
        "stderr": proc.stderr[-4000:],
    }


@app.get("/api/benchmark")
def get_benchmark():
    """Parse benchmark_results.txt into structured per-model tables + the peak
    speedup headline for the dashboard."""
    if not BENCHMARK_PATH.exists():
        return {"models": [], "raw": "", "peak": None}
    raw = BENCHMARK_PATH.read_text()
    models = []
    current = None
    peak = {"speedup": 0.0, "context": None, "model": None}
    for line in raw.splitlines():
        header = re.match(r"^(\S.*?)\s*\(([^)]*)\)\s*$", line)
        row = re.match(r"^\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)x\s*$", line)
        if header:
            current = {"name": header.group(1).strip(), "params": header.group(2).strip(), "rows": []}
            models.append(current)
        elif row and current is not None:
            speedup = float(row.group(4))
            current["rows"].append({
                "context": int(row.group(1)),
                "no_kv_ms": float(row.group(2)),
                "kv_ms": float(row.group(3)),
                "speedup": speedup,
            })
            if speedup > peak["speedup"]:
                peak = {"speedup": speedup, "context": int(row.group(1)), "model": current["name"]}
    return {"models": models, "raw": raw, "peak": peak}


# Reference solutions live in TorchCode/solutions/<NN>_<id>_solution.ipynb, each
# with a code cell marked "# ✅ SOLUTION". The IDE serves the empty template by
# default; this lets it reveal the solution on demand.
SOLUTIONS_DIR = TORCHCODE_DIR / "solutions"
_SOLUTION_FILES = {}
for _p in sorted(SOLUTIONS_DIR.glob("*_solution.ipynb")):
    _m = re.match(r"^\d+_(.+)_solution\.ipynb$", _p.name)
    if _m:
        _SOLUTION_FILES[_m.group(1)] = _p


@app.get("/api/solution/{task_id}")
def get_solution(task_id: str):
    p = _SOLUTION_FILES.get(task_id)
    if p is None or not p.exists():
        raise HTTPException(status_code=404, detail="No reference solution for this task.")
    nb = json.loads(p.read_text())
    task = get_task(task_id)
    fn = task["function_name"] if task else ""
    code = ""
    for c in nb.get("cells", []):
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source", []))
        if "✅ SOLUTION" in src or (fn and (f"def {fn}" in src or f"class {fn}" in src)):
            code = src
            break
    code = "\n".join(line for line in code.splitlines() if "✅ SOLUTION" not in line).strip()
    return {"id": task_id, "code": code}


# ─────────────────────────────────────────────────────────────────────────────
# GPT-2 本地续写/对话 playground —— 用 HF 预训练 gpt2(86.8M),懒加载(首调下载 ~500MB)。
# 注意: gpt2 是 base LM,做的是文本续写,不是 instruct 对话。
# ─────────────────────────────────────────────────────────────────────────────
_GPT2 = {"model": None, "tok": None, "device": None, "error": None}


def _load_gpt2():
    if _GPT2["model"] is None and _GPT2["error"] is None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
            tok = AutoTokenizer.from_pretrained("gpt2")
            model = AutoModelForCausalLM.from_pretrained("gpt2").to(dev).eval()
            _GPT2.update(model=model, tok=tok, device=dev)
        except Exception as e:  # noqa: BLE001
            _GPT2["error"] = f"{type(e).__name__}: {e}"
    return _GPT2


class GenRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 80
    temperature: float = 0.8
    top_k: int = 40


@app.get("/api/gpt2/status")
def gpt2_status():
    return {"loaded": _GPT2["model"] is not None, "device": _GPT2["device"], "error": _GPT2["error"]}


@app.post("/api/gpt2/generate")
def gpt2_generate(req: GenRequest):
    import torch
    g = _load_gpt2()
    if g["model"] is None:
        raise HTTPException(status_code=503, detail=f"gpt2 加载失败: {g['error']}")
    tok, model, dev = g["tok"], g["model"], g["device"]
    enc = tok(req.prompt or tok.eos_token, return_tensors="pt").to(dev)
    n_in = enc["input_ids"].shape[1]
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max(1, min(int(req.max_new_tokens), 200)),
            do_sample=req.temperature > 0,
            temperature=max(float(req.temperature), 1e-5),
            top_k=int(req.top_k) if req.top_k and req.top_k > 0 else 0,
            pad_token_id=tok.eos_token_id,
        )
    dt = time.perf_counter() - t0
    n_new = int(out[0].shape[0] - n_in)
    completion = tok.decode(out[0][n_in:], skip_special_tokens=True)
    return {
        "completion": completion,
        "n_new": n_new,
        "ms": dt * 1000,
        "tok_per_s": (n_new / dt) if dt > 0 else 0,
        "device": dev,
    }
