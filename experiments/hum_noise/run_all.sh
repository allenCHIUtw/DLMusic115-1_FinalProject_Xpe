#!/bin/bash
# 擬合完成後：產生 θ → 訓練 12 個模型（同時抽 TEST 的 f0）→ 評估
cd "$(dirname "$0")/../.."
export POP909_ROOT=$HOME/data/POP909-Dataset/POP909 HUMTRANS_ROOT=$HOME/data/HumTrans OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PY=$HOME/.venvs/humnoise/bin/python; E=experiments/hum_noise; L=runs/hum_noise/logs
for i in $(seq 360); do [ -f runs/hum_noise/fit/fit.json ] && break; sleep 10; done
sleep 5
$PY $E/make_thetas.py > $L/thetas.log 2>&1 || { tail $L/thetas.log; exit 1; }
cat $L/thetas.log
$PY $E/evaluate.py --f0-only --jobs 3 > $L/f0.log 2>&1 &
F=$!
JOBS=${JOBS:-2} $E/run_train.sh
wait $F; cat $L/f0.log
for c in none random hand fitted; do for s in 0 1 2; do [ -f $L/${c}_s$s.done ] || { echo "缺 ${c}_s$s，不評估"; exit 1; }; done; done
$PY $E/evaluate.py --jobs 6 > $L/eval.log 2>&1; echo "eval exit $?"; tail -5 $L/eval.log
