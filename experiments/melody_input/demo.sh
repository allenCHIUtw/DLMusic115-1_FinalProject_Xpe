#!/usr/bin/env bash
# 從任何目錄執行 bash experiments/melody_input/demo.sh 模型目錄 [輸出資料夾]
# 可用 MELODY_PYTHON 指定執行檔，用 POP909_ROOT 指定資料集。
set -eu
if [ "$#" -lt 1 ]; then
  echo "用法：bash experiments/melody_input/demo.sh 模型目錄 [輸出資料夾]" >&2
  exit 2
fi
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
examples="$script_dir/../../../score2vocal/examples"
out=${2:-"$script_dir/../../runs/melody_input_demo"}
py=${MELODY_PYTHON:-python}
if ! command -v "$py" >/dev/null && [ -x "$HOME/miniconda3/envs/pt/bin/python" ]; then
  py="$HOME/miniconda3/envs/pt/bin/python"
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
for instrument in piano violin trumpet; do
  bars=2
  if [ "$instrument" = piano ]; then
    bars=4
  fi
  "$py" "$script_dir/run.py" "$examples/$instrument.mid" --source "$instrument" \
    --bars "$bars" --checkpoint "$1" --out "$out/$instrument"
done
