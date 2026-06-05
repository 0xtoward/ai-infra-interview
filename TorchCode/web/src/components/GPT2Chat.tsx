"use client";

import React, { useEffect, useRef, useState } from "react";
import { Play, RotateCcw } from "lucide-react";

const API_BASE = "http://localhost:8000/api";

type GenResp = { completion: string; n_new: number; ms: number; tok_per_s: number; device: string };

const SEEDS = [
  "Once upon a time, in a small village by the sea,",
  "The key idea behind the Transformer architecture is",
  "Q: What is the capital of France?\nA:",
  "def fibonacci(n):\n    # returns the n-th Fibonacci number\n",
];

export default function GPT2Chat() {
  const [text, setText] = useState(SEEDS[0]);
  const [maxTokens, setMaxTokens] = useState(60);
  const [temperature, setTemperature] = useState(0.8);
  const [topK, setTopK] = useState(40);
  const [loading, setLoading] = useState(false);
  const [stats, setStats] = useState<GenResp | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [device, setDevice] = useState<string | null>(null);
  const [everLoaded, setEverLoaded] = useState(false);
  const taRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    fetch(`${API_BASE}/gpt2/status`)
      .then((r) => r.json())
      .then((d) => { setDevice(d.device); setEverLoaded(!!d.loaded); })
      .catch(() => {});
  }, []);

  const generate = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/gpt2/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: text, max_new_tokens: maxTokens, temperature, top_k: topK }),
      });
      if (!res.ok) {
        const e = await res.json().catch(() => ({ detail: "生成失败" }));
        throw new Error(e.detail || `HTTP ${res.status}`);
      }
      const data: GenResp = await res.json();
      setStats(data);
      setDevice(data.device);
      setEverLoaded(true);
      setText((t) => t + data.completion);
      setTimeout(() => {
        const ta = taRef.current;
        if (ta) ta.scrollTop = ta.scrollHeight;
      }, 0);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="h-full overflow-y-auto bg-[#1e1e1e] text-white">
      <div className="max-w-4xl mx-auto px-6 py-8">
        <header className="mb-5">
          <h1 className="text-2xl font-bold">
            GPT-2 Playground <span className="text-gray-500 font-normal text-lg">· 本地续写</span>
          </h1>
          <p className="text-gray-400 mt-2 text-sm">
            HF 预训练 <span className="text-gray-200">gpt2 (86.8M)</span> 跑在本机
            {device ? <span className="text-[#7db3ff]"> · {device}</span> : ""}。
            它是 <span className="text-gray-200">base LM</span>:做的是<span className="text-[#ff8a4c]">文本续写</span>(把你给的文字往下写),不是 instruct 对话。
            <code className="bg-black/40 px-1.5 py-0.5 rounded mx-1 text-xs">generate(use_cache=True)</code> 内部就用了 KV cache。
          </p>
        </header>

        {!everLoaded && (
          <div className="mb-4 p-3 bg-[#26344a]/40 border border-[#2f4159] rounded-lg text-[#9cc4ff] text-xs">
            首次「续写」会加载 gpt2 权重(~500MB,本仓库已预热缓存),稍等几秒;之后即时。
          </div>
        )}

        {/* 控制 */}
        <div className="flex flex-wrap items-center gap-5 mb-3 bg-[#252526] border border-[#383838] rounded-xl px-5 py-4">
          <Knob label="max tokens" value={maxTokens} min={1} max={200} step={1} onChange={setMaxTokens} />
          <Knob label="temperature" value={temperature} min={0} max={1.5} step={0.05} onChange={setTemperature} fmt={(v) => v.toFixed(2)} />
          <Knob label="top_k" value={topK} min={0} max={100} step={1} onChange={setTopK} hint="0=关闭" />
        </div>

        {/* 文本区 */}
        <textarea
          ref={taRef}
          value={text}
          onChange={(e) => setText(e.target.value)}
          spellCheck={false}
          className="w-full h-[44vh] resize-y bg-[#181818] border border-[#383838] rounded-xl p-4 font-mono text-sm leading-relaxed text-gray-100 outline-none focus:border-[#4a5b73]"
        />

        {/* 动作 + 状态 */}
        <div className="mt-3 flex items-center gap-3 flex-wrap">
          <button
            onClick={generate}
            disabled={loading}
            className="flex items-center gap-2 px-5 py-2 rounded-md bg-gradient-to-r from-sky-500 to-indigo-500 hover:from-sky-400 hover:to-indigo-400 disabled:opacity-50 transition-colors font-semibold"
          >
            {loading ? <span className="animate-spin">⏳</span> : <Play className="w-4 h-4 fill-current" />}
            {loading ? "生成中…" : "续写 ▶"}
          </button>
          <button
            onClick={() => { setText(""); setStats(null); setError(null); }}
            className="flex items-center gap-2 px-3 py-2 rounded-md bg-[#3c3c3c] hover:bg-[#4c4c4c] transition-colors text-sm"
          >
            <RotateCcw className="w-3.5 h-3.5" /> 清空
          </button>

          <div className="flex items-center gap-2 text-xs text-gray-500">
            <span>种子:</span>
            {SEEDS.map((s, i) => (
              <button key={i} onClick={() => setText(s)} className="px-2 py-1 rounded bg-[#2a2a2a] hover:bg-[#333] text-gray-300 transition-colors">
                {i === 2 ? "Q/A" : i === 3 ? "code" : i === 1 ? "transformer" : "story"}
              </button>
            ))}
          </div>

          {stats && (
            <span className="ml-auto text-xs text-gray-500 font-mono">
              +{stats.n_new} tok · {stats.ms.toFixed(0)}ms · {stats.tok_per_s.toFixed(1)} tok/s · {stats.device}
            </span>
          )}
        </div>

        {error && (
          <div className="mt-3 p-3 bg-red-900/30 border border-red-900 rounded-lg text-red-300 text-sm">
            {error}
            <div className="text-red-400/70 text-xs mt-1">确认后端在 :8000;首次需联网下 gpt2。</div>
          </div>
        )}

        <p className="mt-4 text-xs text-gray-600">
          玩法:写个开头点「续写」,模型把它往下写,结果直接追加到文本里 —— 可反复续。temperature 越高越随机,top_k 限制候选词。
        </p>
      </div>
    </div>
  );
}

function Knob({ label, value, min, max, step, onChange, fmt, hint }: {
  label: string; value: number; min: number; max: number; step: number;
  onChange: (v: number) => void; fmt?: (v: number) => string; hint?: string;
}) {
  return (
    <label className="flex flex-col gap-1">
      <span className="text-xs text-gray-400">
        {label} <span className="text-gray-200 font-mono">{fmt ? fmt(value) : value}</span>
        {hint && <span className="text-gray-600"> · {hint}</span>}
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-40 accent-sky-500"
      />
    </label>
  );
}
