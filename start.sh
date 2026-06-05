#!/usr/bin/env bash
# ───────────────────────────────────────────────────────────────────────────
# 一键启动「统一面板」: 后端 FastAPI(:8000) + 前端 Next.js(:3000)
#
#   ./start.sh            # 启动,然后浏览器开 http://localhost:3000
#   Ctrl+C               # 一次性停掉前后端
#
# 开机后只跑这一条即可。想要别名: 在 ~/.zshrc 加
#   alias panel='/Users/ql/cursor/interview/start.sh'
# ───────────────────────────────────────────────────────────────────────────
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="$ROOT/.venv/bin/python"

# 清掉占用 8000/3000 的旧进程(避免端口冲突)
lsof -ti:8000 2>/dev/null | xargs kill -9 2>/dev/null || true
lsof -ti:3000 2>/dev/null | xargs kill -9 2>/dev/null || true

# 后端(后台)
echo "▶ 后端 FastAPI  → http://127.0.0.1:8000"
"$PY" -m uvicorn api.main:app --app-dir "$ROOT/TorchCode" --host 127.0.0.1 --port 8000 \
  > /tmp/interview_api.log 2>&1 &
BACK=$!

# Ctrl+C / 退出时,连后端 + 前端一起收
cleanup() {
  echo
  echo "■ 停止服务…"
  kill "$BACK" 2>/dev/null || true
  lsof -ti:3000 2>/dev/null | xargs kill -9 2>/dev/null || true
  exit 0
}
trap cleanup INT TERM

# 等后端就绪
printf "  等待后端就绪"
for _ in $(seq 1 40); do
  if curl -sf http://127.0.0.1:8000/api/assets >/dev/null 2>&1; then echo " ✓"; break; fi
  printf "."; sleep 0.5
done

# 前端(前台,Ctrl+C 停)。日志直接打到终端。
echo "▶ 前端 Next.js  → 打开 http://localhost:3000  (Ctrl+C 停止全部)"
echo
npm --prefix "$ROOT/TorchCode/web" run dev

# 若前端自己退出,也收掉后端
cleanup
