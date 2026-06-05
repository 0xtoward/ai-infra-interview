#!/usr/bin/env bash
# 用本目录单独做题 venv(.venv)跑全部 harness。
# 想换解释器:  PY=/path/to/python ./run.sh
DIR="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-$DIR/.venv/bin/python}"

echo "interpreter: $PY"
"$PY" -c "import torch; print('torch', torch.__version__, '| mps', torch.backends.mps.is_available(), '| cuda', torch.cuda.is_available())"
echo

rc=0
for f in matmul_backward.py entropy_logits.py; do
  echo "=== $f ==="
  "$PY" "$DIR/$f" || rc=1
  echo
done
exit $rc
