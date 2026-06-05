"use client";

import React, { useState } from "react";
import Dashboard from "@/components/Dashboard";
import TorchCodeIDE from "@/components/TorchCodeIDE";
import GPT2Chat from "@/components/GPT2Chat";

type View = "dashboard" | "gptcode" | "ide" | "chat";

export default function Home() {
  const [view, setView] = useState<View>("dashboard");
  // 每次点导航自增,Dashboard 监听它清掉详情子页、回到该区列表。
  const [navTick, setNavTick] = useState(0);

  const go = (v: View) => {
    setView(v);
    setNavTick((t) => t + 1);
  };

  return (
    <div className="flex flex-col h-screen bg-[#1e1e1e] text-white font-sans">
      <nav className="flex items-center gap-3 px-5 py-2.5 bg-[#181818] border-b border-[#333] flex-shrink-0">
        <button
          onClick={() => go("dashboard")}
          className="text-base font-bold bg-gradient-to-r from-orange-400 to-red-500 bg-clip-text text-transparent hover:opacity-80 transition-opacity cursor-pointer"
        >
          🔥 Interview Prep
        </button>
        <div className="flex items-center gap-1 bg-[#222] rounded-lg p-1 border border-[#333]">
          <NavTab active={view === "dashboard"} onClick={() => go("dashboard")}>
            ▦ Dashboard
          </NavTab>
          <NavTab active={view === "gptcode"} onClick={() => go("gptcode")}>
            🧩 GPT Code
          </NavTab>
          {/* 进了自定题(GPT Code)就不显示 TorchCode */}
          {view !== "gptcode" && (
            <NavTab active={view === "ide"} onClick={() => go("ide")}>
              {"</>"} TorchCode IDE
            </NavTab>
          )}
          <NavTab active={view === "chat"} onClick={() => go("chat")}>
            💬 GPT-2
          </NavTab>
        </div>
      </nav>

      <div className="flex-1 min-h-0">
        {view === "ide" ? (
          <TorchCodeIDE />
        ) : view === "chat" ? (
          <GPT2Chat />
        ) : (
          <Dashboard
            mode={view === "gptcode" ? "gptcode" : "dashboard"}
            onOpenIDE={() => go("ide")}
            onOpenGPTCode={() => go("gptcode")}
            navTick={navTick}
          />
        )}
      </div>
    </div>
  );
}

function NavTab({ active, onClick, children }: { active: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      onClick={onClick}
      className={`px-4 py-1.5 rounded-md text-sm font-medium transition-colors ${
        active ? "bg-[#3a3a3a] text-white shadow-sm" : "text-gray-400 hover:text-gray-200 hover:bg-[#2c2c2c]"
      }`}
    >
      {children}
    </button>
  );
}
