"""
HF gpt2 上验证 KV cache:model.generate(use_cache=True/False)
  - 贪心解码下,cache ON 与 OFF 的输出应逐 token 相等(呼应 kv_cache 题的 cached==baseline)
  - 测加速比 + 统一内存用量(MPS 分配 + 进程 RSS)

跑: .venv/bin/python llm_efficiency/kv_cache/benchmark_hf_gpt2_cache.py
"""
import resource
import threading
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def rss_mb():
    # macOS: ru_maxrss 单位是 bytes(峰值常驻内存,进程级、单调)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def mps_alloc_mb():
    return torch.mps.current_allocated_memory() / 1e6 if DEV == "mps" else 0.0


def sync():
    if DEV == "mps":
        torch.mps.synchronize()


def gen_with_peak(model, ids, n_new, use_cache, eos):
    """跑一次 generate,后台线程采样 MPS 峰值分配。返回 (out, 秒, 峰值MB)。"""
    peak = [0.0]
    stop = [False]

    def sampler():
        while not stop[0]:
            peak[0] = max(peak[0], mps_alloc_mb())
            time.sleep(0.005)

    th = threading.Thread(target=sampler)
    th.start()
    sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=n_new, do_sample=False,
                             use_cache=use_cache, pad_token_id=eos)
    sync()
    dt = time.perf_counter() - t0
    stop[0] = True
    th.join()
    return out, dt, peak[0]


def main():
    print(f"device: {DEV}")
    print(f"加载前: RSS {rss_mb():.0f} MB")
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").to(DEV).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"加载后: gpt2 {n_params:.1f}M · RSS {rss_mb():.0f} MB · MPS alloc {mps_alloc_mb():.0f} MB\n")

    ids = tok("The history of artificial intelligence began", return_tensors="pt").input_ids.to(DEV)
    eos = tok.eos_token_id

    # 预热
    for uc in (True, False):
        with torch.no_grad():
            model.generate(ids, max_new_tokens=8, do_sample=False, use_cache=uc, pad_token_id=eos)
    sync()

    print(f"{'gen':>5} | {'cache ON':>18} | {'cache OFF':>18} | {'speedup':>8} | {'相等':>4} | {'MPS峰值 ON/OFF':>16}")
    print("-" * 88)
    for n_new in (64, 128, 256, 512):
        if DEV == "mps":
            torch.mps.empty_cache()
        out_on, t_on, peak_on = gen_with_peak(model, ids, n_new, True, eos)
        if DEV == "mps":
            torch.mps.empty_cache()
        out_off, t_off, peak_off = gen_with_peak(model, ids, n_new, False, eos)
        same = torch.equal(out_on, out_off)
        print(f"{n_new:>5} | {t_on*1e3:7.0f}ms {n_new/t_on:5.0f} tok/s | "
              f"{t_off*1e3:7.0f}ms {n_new/t_off:5.0f} tok/s | {t_off/t_on:6.2f}x | "
              f"{'✓' if same else '✗':>4} | {peak_on:6.0f}/{peak_off:.0f} MB")

    print(f"\n进程峰值 RSS(统一内存占用): {rss_mb():.0f} MB")
    print("注: cache ON 存 KV(显存随序列增长但单步只算 1 token);OFF 不存但每步重算整串 → O(T²)。")


if __name__ == "__main__":
    main()
