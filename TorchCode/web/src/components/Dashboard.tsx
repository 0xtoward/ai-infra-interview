"use client";

import React, { useEffect, useState } from "react";
import Editor from "@monaco-editor/react";
import { Play, Check, X, ChevronDown, AlertCircle } from "lucide-react";

const API_BASE = "http://localhost:8000/api";

type ProgressTask = { id: string; title: string; difficulty: string; status: string };
type Progress = { solved: number; total: number; tasks: ProgressTask[] };
type AssetFile = { rel: string; abs: string };
type Asset = { id: string; title: string; tag: string; category: string; blurb: string; expected: string; practice: AssetFile | null; solution: AssetFile | null };
type RunResult = {
  id: string; success: boolean; passed: number | null; total: number | null;
  duration_ms: number; stdout: string; stderr: string; timed_out?: boolean;
};
type BenchRow = { context: number; no_kv_ms: number; kv_ms: number; speedup: number };
type BenchModel = { name: string; params: string; rows: BenchRow[] };
type Benchmark = { models: BenchModel[]; peak: { speedup: number; context: number; model: string } | null };

const DIFF_ORDER = ["Easy", "Medium", "Hard"] as const;
const DIFF_DOT: Record<string, string> = { Easy: "#2cbb5d", Medium: "#ffc01e", Hard: "#ef4743" };
const STATUS_COLOR: Record<string, string> = { solved: "#2cbb5d", attempted: "#ffc01e", todo: "#3a3a3a" };

export default function Dashboard({ onOpenIDE, onOpenGPTCode, navTick, mode }: { onOpenIDE: () => void; onOpenGPTCode: () => void; navTick?: number; mode: "dashboard" | "gptcode" }) {
  const [progress, setProgress] = useState<Progress | null>(null);
  const [assets, setAssets] = useState<Asset[]>([]);
  const [benchmark, setBenchmark] = useState<Benchmark | null>(null);
  const [runResults, setRunResults] = useState<Record<string, RunResult | "loading">>({});
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [copied, setCopied] = useState<string | null>(null);
  const [offline, setOffline] = useState(false);
  const [detail, setDetail] = useState<string | null>(null);
  const [detailMode, setDetailMode] = useState<"practice" | "solution">("practice");
  const [fileContent, setFileContent] = useState<Record<string, string>>({});

  // 点顶部任意导航 → navTick 自增 → 退出详情子页,回到该区列表。
  useEffect(() => {
    setDetail(null);
  }, [navTick]);

  useEffect(() => {
    Promise.all([
      fetch(`${API_BASE}/progress`).then((r) => r.json()),
      fetch(`${API_BASE}/assets`).then((r) => r.json()),
      fetch(`${API_BASE}/benchmark`).then((r) => r.json()),
    ])
      .then(([p, a, b]) => { setProgress(p); setAssets(a); setBenchmark(b); })
      .catch(() => setOffline(true));
  }, []);

  const runAsset = async (id: string) => {
    setRunResults((prev) => ({ ...prev, [id]: "loading" }));
    try {
      const res = await fetch(`${API_BASE}/run/${id}`, { method: "POST" });
      const data: RunResult = await res.json();
      setRunResults((prev) => ({ ...prev, [id]: data }));
      setExpanded((prev) => ({ ...prev, [id]: true }));
    } catch {
      setRunResults((prev) => ({
        ...prev,
        [id]: { id, success: false, passed: null, total: null, duration_ms: 0, stdout: "", stderr: "无法连接后端 (FastAPI 是否在 :8000 运行?)" },
      }));
    }
  };

  const fetchFile = async (rel?: string | null) => {
    if (!rel || fileContent[rel] !== undefined) return;
    try {
      const res = await fetch(`${API_BASE}/file?path=${encodeURIComponent(rel)}`);
      const data = await res.json();
      setFileContent((p) => ({ ...p, [rel]: data.content ?? "# (空文件)" }));
    } catch {
      setFileContent((p) => ({ ...p, [rel]: "# 加载失败,后端是否在 :8000 运行?" }));
    }
  };

  const openDetail = (a: Asset) => {
    setDetail(a.id);
    setDetailMode("practice");
    fetchFile(a.practice?.rel);
    fetchFile(a.solution?.rel);
  };

  const copyPath = (abs: string, key: string) => {
    navigator.clipboard?.writeText(abs);
    setCopied(key);
    setTimeout(() => setCopied((c) => (c === key ? null : c)), 1500);
  };

  const diffStats = DIFF_ORDER.map((d) => {
    const all = progress?.tasks.filter((t) => t.difficulty === d) ?? [];
    return { diff: d, solved: all.filter((t) => t.status === "solved").length, total: all.length };
  });

  const solvedTitles = progress?.tasks.filter((t) => t.status === "solved").map((t) => t.title) ?? [];
  const peak = benchmark?.peak;
  const progressPct = progress ? Math.round((progress.solved / progress.total) * 100) : 0;

  // ── 自定题详情子页:同一道题下,练习(空模板) 与 参考解 分开 ──
  const detailAsset = assets.find((a) => a.id === detail);
  if (detailAsset) {
    const r = runResults[detailAsset.id];
    const loading = r === "loading";
    const result = r && r !== "loading" ? r : null;
    const runNote =
      "Run 在后端 venv 跑该题测试:练习是空模板/埋雷,未完成时会红 —— 红的那条即提示;切到「参考解」看改对后的样子。";
    return (
      <div className="h-full overflow-y-auto bg-[#1e1e1e] text-white">
        <div className="max-w-6xl mx-auto px-6 py-8">
          <button onClick={() => setDetail(null)} className="text-sm text-gray-400 hover:text-gray-200 transition-colors mb-5">
            ← 返回题单
          </button>
          <div className="flex items-center gap-3 flex-wrap mb-1">
            <h1 className="text-2xl font-bold">{detailAsset.title}</h1>
            <span className="text-[10px] uppercase tracking-wider px-2 py-0.5 rounded bg-[#333] text-gray-400">{detailAsset.tag}</span>
            <span className="text-xs text-gray-500">期望 {detailAsset.expected}</span>
          </div>
          <p className="text-sm text-gray-400 mb-6">{detailAsset.blurb}</p>

          {/* 练习 / 参考解 —— 点切换,不并列 */}
          <div className="flex items-center gap-1 bg-[#222] rounded-lg p-1 border border-[#333] w-fit mb-4">
            <button
              onClick={() => setDetailMode("practice")}
              className={`px-4 py-1.5 rounded-md text-sm font-medium transition-colors ${detailMode === "practice" ? "bg-[#3a3a3a] text-[#ff8a4c]" : "text-gray-400 hover:text-gray-200"}`}
            >
              练习 · practice
            </button>
            <button
              onClick={() => setDetailMode("solution")}
              className={`px-4 py-1.5 rounded-md text-sm font-medium transition-colors ${detailMode === "solution" ? "bg-[#3a3a3a] text-[#7db3ff]" : "text-gray-400 hover:text-gray-200"}`}
            >
              参考解 · solution
            </button>
          </div>

          {detailMode === "practice" ? (
            <FilePanel kind="练习 · practice" hint="空模板,自己写" accent="#ff8a4c" file={detailAsset.practice}
              content={detailAsset.practice ? fileContent[detailAsset.practice.rel] : undefined} copiedKey={copied} onCopy={copyPath} />
          ) : (
            <FilePanel kind="参考解 · solution" hint="已验证答案,对照用" accent="#7db3ff" file={detailAsset.solution}
              content={detailAsset.solution ? fileContent[detailAsset.solution.rel] : undefined} copiedKey={copied} onCopy={copyPath} />
          )}

          <div className="mt-5 bg-[#252526] border border-[#383838] rounded-xl p-4">
            <div className="flex items-center gap-3 flex-wrap">
              <span className="text-sm text-gray-400">一键验证：</span>
              <button
                onClick={() => runAsset(detailAsset.id)}
                disabled={loading}
                className="flex items-center gap-2 px-3 py-1.5 rounded-md bg-[#2d2d2d] border border-[#454545] text-gray-200 hover:bg-[#383838] disabled:opacity-50 transition-colors text-sm font-medium"
              >
                {loading ? <span className="animate-spin">⏳</span> : <Play className="w-3.5 h-3.5 fill-current" />}
                {loading ? "运行中…" : "Run 测试"}
              </button>
              {result && (
                <span className={`flex items-center gap-1.5 text-sm font-medium ${result.success ? "text-green-400" : "text-red-400"}`}>
                  {result.success ? <Check className="w-4 h-4" strokeWidth={3} /> : <X className="w-4 h-4" strokeWidth={3} />}
                  {result.passed != null ? `${result.passed}/${result.total}` : (result.success ? "passed" : "failed")}
                  <span className="text-gray-500 font-normal">· {(result.duration_ms / 1000).toFixed(1)}s</span>
                </span>
              )}
              {loading && <span className="text-xs text-gray-500">首跑含 torch import,可能数十秒…</span>}
            </div>
            <p className="text-xs text-gray-600 mt-2">{runNote}</p>
            {result && (result.stdout || result.stderr) && (
              <div className="mt-3">
                <button
                  onClick={() => setExpanded((p) => ({ ...p, [detailAsset.id]: !p[detailAsset.id] }))}
                  className="flex items-center gap-1.5 text-xs text-gray-400 hover:text-gray-200 transition-colors"
                >
                  <ChevronDown className={`w-3.5 h-3.5 transition-transform ${expanded[detailAsset.id] ? "rotate-180" : ""}`} />
                  输出
                </button>
                {expanded[detailAsset.id] && (
                  <pre className="mt-2 text-xs font-mono text-gray-300 bg-[#181818] border border-[#333] rounded-lg p-3 max-h-72 overflow-auto whitespace-pre-wrap">
                    {(result.stdout || "") + (result.stderr ? "\n[stderr]\n" + result.stderr : "")}
                  </pre>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    );
  }

  // ── GPT Code 视图:自定题题单 ──
  if (mode === "gptcode") {
    return (
      <div className="h-full overflow-y-auto bg-[#1e1e1e] text-white">
        <div className="max-w-6xl mx-auto px-6 py-8">
          <header className="mb-6">
            <h1 className="text-2xl font-bold">
              GPT Code <span className="text-gray-500 font-normal text-lg">· 自定题 / 真题</span>
            </h1>
            <p className="text-gray-400 mt-2 text-sm">
              {assets.length} 题 · 每题 <span className="text-[#ff8a4c]">练习(空模板/埋雷)</span> 与 <span className="text-[#7db3ff]">参考解</span> 分开;点开进子页,可在自己的 IDE 打开。
            </p>
          </header>

          {offline && (
            <div className="mb-6 p-4 bg-red-900/30 border border-red-900 rounded-lg text-red-300 text-sm flex items-start gap-3">
              <AlertCircle className="w-5 h-5 flex-shrink-0 mt-0.5" />
              <div>后端未连接 —— 请启动 FastAPI(:8000)后刷新。</div>
            </div>
          )}

          {[...new Set(assets.map((a) => a.category))].map((cat) => {
            const items = assets.filter((a) => a.category === cat);
            return (
              <section key={cat} className="mb-8">
                <h3 className="text-sm font-semibold text-gray-300 mb-3">
                  {cat} <span className="text-gray-600 font-normal">· {items.length}</span>
                </h3>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {items.map((a) => {
                    const r = runResults[a.id];
                    const result = r && r !== "loading" ? r : null;
                    return (
                      <button
                        key={a.id}
                        onClick={() => openDetail(a)}
                        className="text-left bg-[#252526] border border-[#383838] hover:border-[#4a4a4a] hover:bg-[#29292a] rounded-xl p-5 transition-colors group"
                      >
                        <div className="flex items-start justify-between gap-3">
                          <div className="flex items-center gap-2 flex-wrap">
                            <h3 className="font-semibold text-white">{a.title}</h3>
                            <span className="text-[10px] uppercase tracking-wider px-2 py-0.5 rounded bg-[#333] text-gray-400">{a.tag}</span>
                          </div>
                          <span className="text-xs text-gray-500 whitespace-nowrap mt-1">期望 {a.expected}</span>
                        </div>
                        <p className="text-sm text-gray-400 mt-1.5 leading-relaxed">{a.blurb}</p>
                        <div className="mt-4 flex items-center justify-between">
                          <span className="flex items-center gap-2 text-xs">
                            <span className="px-2 py-0.5 rounded bg-[#2a2118] text-[#ff8a4c]">练习</span>
                            <span className="px-2 py-0.5 rounded bg-[#1a2433] text-[#7db3ff]">参考解</span>
                            {result && (
                              <span className={result.success ? "text-green-400" : "text-red-400"}>
                                · 上次 {result.passed != null ? `${result.passed}/${result.total}` : (result.success ? "✓" : "✗")}
                              </span>
                            )}
                          </span>
                          <span className="text-sm text-gray-400 group-hover:text-white transition-colors">打开 →</span>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </section>
            );
          })}
        </div>
      </div>
    );
  }

  return (
    <div className="h-full overflow-y-auto bg-[#1e1e1e] text-white">
      <div className="max-w-6xl mx-auto px-6 py-8">
        {/* Hero */}
        <header className="mb-8">
          <h1 className="text-3xl font-bold">
            面试题 · <span className="bg-gradient-to-r from-orange-400 to-red-500 bg-clip-text text-transparent">统一面板</span>
          </h1>
          <p className="text-gray-400 mt-2 text-sm">
            一个入口覆盖全部资产：TorchCode 刷题平台、MiniGPT + KV Cache、自写两题、LoRA 作业、KV Cache benchmark。
            一键跑测、看进度，无需再记命令。
          </p>
        </header>

        {offline && (
          <div className="mb-6 p-4 bg-red-900/30 border border-red-900 rounded-lg text-red-300 text-sm flex items-start gap-3">
            <AlertCircle className="w-5 h-5 flex-shrink-0 mt-0.5" />
            <div>
              <div className="font-semibold mb-1">后端未连接</div>
              <div className="text-red-400/90">
                请启动 FastAPI：
                <code className="bg-black/40 px-2 py-0.5 rounded mx-1">.venv/bin/python -m uvicorn api.main:app --app-dir TorchCode --port 8000</code>
                然后刷新本页。
              </div>
            </div>
          </div>
        )}

        {/* Stat cards */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-10">
          <StatCard label="TorchCode 进度" value={progress ? `${progress.solved}/${progress.total}` : "—"} accent="#ff8a4c">
            <div className="mt-3 h-1.5 w-full bg-[#333] rounded-full overflow-hidden">
              <div className="h-full bg-gradient-to-r from-orange-400 to-red-500" style={{ width: `${progressPct}%` }} />
            </div>
          </StatCard>
          <StatCard label="核心复现 · KV Cache" value="21/21" accent="#2cbb5d">
            <div className="mt-3 text-xs text-gray-500">cached 输出 == non-cached baseline · 逐 token</div>
          </StatCard>
          <StatCard label="KV Cache 峰值加速" value={peak ? `${peak.speedup.toFixed(2)}×` : "—"} accent="#4ca3ff">
            <div className="mt-3 text-xs text-gray-500">{peak ? `@ T=${peak.context} (${peak.model}) · O(T²)→O(T)` : ""}</div>
          </StatCard>
        </div>

        {/* TorchCode platform */}
        <Section title="刷题平台 · TorchCode" subtitle={`${progress?.total ?? 40} 题 · judge 自动判 · Monaco 编辑器`}>
          <div className="bg-[#252526] border border-[#383838] rounded-xl p-6">
            <div className="flex flex-col md:flex-row md:items-center gap-6">
              <div className="flex-1">
                <div className="flex items-baseline gap-3">
                  <span className="text-4xl font-bold text-white">{progress?.solved ?? "—"}</span>
                  <span className="text-gray-500">/ {progress?.total ?? 40} solved</span>
                </div>
                <div className="flex gap-4 mt-4">
                  {diffStats.map((s) => (
                    <div key={s.diff} className="flex items-center gap-2 text-sm">
                      <span className="w-2.5 h-2.5 rounded-full" style={{ background: DIFF_DOT[s.diff] }} />
                      <span className="text-gray-300">{s.diff}</span>
                      <span className="text-gray-500">{s.solved}/{s.total}</span>
                    </div>
                  ))}
                </div>
              </div>
              <button
                onClick={onOpenIDE}
                className="flex items-center justify-center gap-2 px-6 py-3 rounded-lg bg-gradient-to-r from-orange-500 to-red-500 hover:from-orange-400 hover:to-red-400 transition-colors font-semibold whitespace-nowrap"
              >
                <Play className="w-4 h-4 fill-current" /> 打开 IDE 刷题 →
              </button>
            </div>

            {/* Heatmap */}
            <div className="mt-6 pt-5 border-t border-[#383838]">
              <div className="flex flex-wrap gap-1.5">
                {(progress?.tasks ?? []).map((t) => (
                  <div
                    key={t.id}
                    title={`${t.title} · ${t.difficulty} · ${t.status}`}
                    className="w-4 h-4 rounded-sm transition-transform hover:scale-125 cursor-default"
                    style={{ background: STATUS_COLOR[t.status] ?? "#3a3a3a" }}
                  />
                ))}
              </div>
              {solvedTitles.length > 0 && (
                <div className="mt-4 flex flex-wrap gap-2">
                  {solvedTitles.map((title) => (
                    <span key={title} className="flex items-center gap-1 text-xs px-2.5 py-1 rounded-full bg-[#2c4034] text-[#2cbb5d]">
                      <Check className="w-3 h-3" strokeWidth={3} /> {title}
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>
        </Section>

        {/* GPT Code 自定题 —— 独立入口 */}
        <Section title="自定题 · GPT Code" subtitle="自写/作业 + OpenAI/Anthropic 真题 + GPT 埋雷 debug —— 练习 / 参考解分离">
          <button
            onClick={onOpenGPTCode}
            className="w-full text-left bg-[#252526] border border-[#383838] hover:border-[#4a4a4a] hover:bg-[#29292a] rounded-xl p-6 transition-colors group"
          >
            <div className="flex flex-col md:flex-row md:items-center gap-6">
              <div className="flex-1">
                <div className="flex items-baseline gap-3">
                  <span className="text-4xl font-bold text-white">{assets.length || 4}</span>
                  <span className="text-gray-500">题 · 练习 + 参考解</span>
                </div>
                <div className="flex flex-wrap gap-2 mt-4">
                  {(assets.length
                    ? [...new Set(assets.map((a) => a.category))].map((c) => `${c} · ${assets.filter((a) => a.category === c).length}`)
                    : ["自写 · 作业", "OpenAI · 系统题", "Anthropic · LRU", "GPT 埋雷 debug"]
                  ).map((t) => (
                    <span key={t} className="text-xs px-2.5 py-1 rounded-full bg-[#2a2a2a] text-gray-300">{t}</span>
                  ))}
                </div>
              </div>
              <span className="flex items-center justify-center gap-2 px-6 py-3 rounded-lg bg-gradient-to-r from-sky-500 to-indigo-500 group-hover:from-sky-400 group-hover:to-indigo-400 transition-colors font-semibold whitespace-nowrap">
                打开 GPT Code →
              </span>
            </div>
          </button>
        </Section>

        {/* Benchmark */}
        <Section title="KV Cache Benchmark" subtitle="O(T²) → O(T) 在长 context 上的实测兑现">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {(benchmark?.models ?? []).map((m) => (
              <div key={m.name} className="bg-[#252526] border border-[#383838] rounded-xl p-5">
                <div className="flex items-baseline gap-2 mb-3">
                  <h3 className="font-semibold text-white">{m.name}</h3>
                  <span className="text-xs text-gray-500">{m.params}</span>
                </div>
                <table className="w-full text-sm">
                  <thead>
                    <tr className="text-gray-500 text-xs border-b border-[#383838]">
                      <th className="text-left font-medium py-1.5">Context T</th>
                      <th className="text-right font-medium py-1.5">no KV</th>
                      <th className="text-right font-medium py-1.5">KV</th>
                      <th className="text-right font-medium py-1.5">speedup</th>
                    </tr>
                  </thead>
                  <tbody>
                    {m.rows.map((row) => {
                      const hot = row.speedup >= 2;
                      return (
                        <tr key={row.context} className="border-b border-[#2a2a2a] last:border-0">
                          <td className="py-1.5 text-gray-300 font-mono">{row.context}</td>
                          <td className="py-1.5 text-right text-gray-400 font-mono">{row.no_kv_ms.toFixed(2)}</td>
                          <td className="py-1.5 text-right text-gray-400 font-mono">{row.kv_ms.toFixed(2)}</td>
                          <td className={`py-1.5 text-right font-mono font-semibold ${hot ? "text-green-400" : "text-gray-400"}`}>
                            {row.speedup.toFixed(2)}×
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ))}
          </div>
        </Section>

        <footer className="mt-10 pt-6 border-t border-[#2a2a2a] text-xs text-gray-600">
          后端 FastAPI :8000 · 前端 Next.js :3000 · 数据实时读自 progress.json / 各题 harness / benchmark_results.txt
        </footer>
      </div>
    </div>
  );
}

function StatCard({ label, value, accent, children }: { label: string; value: string; accent: string; children?: React.ReactNode }) {
  return (
    <div className="bg-[#252526] border border-[#383838] rounded-xl p-5">
      <div className="text-xs text-gray-500 uppercase tracking-wider">{label}</div>
      <div className="text-3xl font-bold mt-1" style={{ color: accent }}>{value}</div>
      {children}
    </div>
  );
}

function Section({ title, subtitle, children }: { title: string; subtitle?: string; children: React.ReactNode }) {
  return (
    <section className="mb-10">
      <div className="mb-4">
        <h2 className="text-lg font-semibold text-white">{title}</h2>
        {subtitle && <p className="text-sm text-gray-500 mt-0.5">{subtitle}</p>}
      </div>
      {children}
    </section>
  );
}

function FilePanel({ kind, hint, accent, file, content, copiedKey, onCopy }: {
  kind: string; hint: string; accent: string; file: AssetFile | null;
  content?: string; copiedKey: string | null; onCopy: (abs: string, key: string) => void;
}) {
  if (!file) {
    return (
      <div className="bg-[#252526] border border-[#383838] rounded-xl p-5 text-sm text-gray-500">
        <span className="font-semibold" style={{ color: accent }}>{kind}</span> · 暂无
      </div>
    );
  }
  return (
    <div className="bg-[#252526] border border-[#383838] rounded-xl overflow-hidden flex flex-col">
      <div className="px-4 py-3 border-b border-[#383838]">
        <div className="flex items-center gap-2 mb-2">
          <span className="w-2 h-2 rounded-full" style={{ background: accent }} />
          <span className="font-semibold" style={{ color: accent }}>{kind}</span>
          <span className="text-xs text-gray-500">— {hint}</span>
        </div>
        <div className="flex items-center gap-2">
          <code className="flex-1 min-w-0 truncate font-mono text-xs text-gray-300 bg-[#181818] border border-[#333] rounded px-2.5 py-1.5">{file.rel}</code>
          <a
            href={`cursor://file/${file.abs}`}
            className="flex-shrink-0 text-xs px-2.5 py-1.5 rounded bg-[#26344a] text-[#7db3ff] hover:bg-[#2f4159] transition-colors whitespace-nowrap"
            title="在 Cursor 中打开此文件"
          >
            在 Cursor 打开
          </a>
          <button
            onClick={() => onCopy(file.abs, file.rel)}
            className="flex-shrink-0 text-xs px-2.5 py-1.5 rounded bg-[#333] text-gray-300 hover:bg-[#3d3d3d] transition-colors whitespace-nowrap"
            title="复制绝对路径"
          >
            {copiedKey === file.rel ? "已复制 ✓" : "复制路径"}
          </button>
        </div>
      </div>
      <div className="h-[460px]">
        <Editor
          height="100%"
          language="python"
          theme="vs-dark"
          value={content ?? "# 加载中…"}
          options={{
            readOnly: true,
            minimap: { enabled: false },
            fontSize: 13,
            lineHeight: 20,
            scrollBeyondLastLine: false,
            padding: { top: 12 },
            fontFamily: "'JetBrains Mono', 'Menlo', 'Monaco', monospace",
          }}
        />
      </div>
    </div>
  );
}
