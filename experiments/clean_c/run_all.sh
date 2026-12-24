#!/bin/bash
# 等資料與 hum_follow → 建快取 → 訓練 9 個模型（中斷後重跑會接續）→ 評估
cd "$(dirname "$0")/../.."
export POP909_ROOT=$HOME/data/POP909-Dataset/POP909 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PY=$HOME/.venvs/humnoise/bin/python R=runs/clean_c FULL=$HOME/data/HumTrans_full
mkdir -p $R/logs $R/models
while ! grep -q '^f0 完成' $R/logs/f0.log; do pgrep -f 'fast_f0.py --run' >/dev/null || { echo "f0 程序中斷"; exit 1; }; sleep 30; done
$PY - <<'P' || exit 1
import json,os;from pathlib import Path
r=Path(os.environ["FULL"]);k=json.loads((r/"train_valid_test_keys.json").read_text())
h={p.stem for p in (Path.home()/".cache/hum_f0_v3/pyin").glob("*.npz")}
n={s:sum(x in h for x in k[s]) for s in ("TRAIN","VALID")};print("f0:",n)
assert n["TRAIN"]>12900 and n["VALID"]>750,"資料不完整"
P
C=$HOME/.cache/humtrans_v35
{ [ -f $C/TRAIN_pyin.pkl ] && [ -f $C/VALID_pyin.pkl ]; } || HUMTRANS_ROOT=$FULL $PY dataloader/humtrans_v35.py --build --jobs 6 > $R/logs/build.log 2>&1 || { tail $R/logs/build.log; exit 1; }
while pgrep -f 'hum_follow/run_all.sh' >/dev/null; do sleep 30; done     # 等 GPU 空出來
one(){ n=$1_s$2; [ -f $R/logs/$n.done ] && return 0
  T=runs/hum_noise/theta
  case $1 in clean_c) f="--theta $T/none.json --bank-p 0 --sigma-max 0";; only_c) f="--theta $T/fitted.json --bank-p 0";; a_c) f="--theta $T/fitted.json";; esac
  $PY src/train_v35.py --chord rel $f --seed $2 --name $n --out $R/models --workers 2 --resume >> $R/logs/$n.log 2>&1 && touch $R/logs/$n.done || echo "失敗 $n"; }
export -f one
for s in 0 1 2; do for c in clean_c only_c a_c; do echo $c $s; done; done | xargs -P ${JOBS:-2} -L1 bash -c 'one "$@"' _
[ $(ls $R/logs/*.done | wc -l) = 9 ] || { echo "有模型沒訓練完，不評估"; exit 1; }
for s in VALID TEST; do
  HUMTRANS_ROOT=$HOME/data/HumTrans $PY experiments/hum_noise/evaluate.py --split $s --models $R/models --conds clean_c only_c a_c none fitted \
    --diffs clean_c:only_c clean_c:a_c clean_c:none only_c:fitted a_c:only_c --out $R/$s.json > $R/logs/eval_$s.log 2>&1 || { tail $R/logs/eval_$s.log; exit 1; }
done
echo "全部完成"
