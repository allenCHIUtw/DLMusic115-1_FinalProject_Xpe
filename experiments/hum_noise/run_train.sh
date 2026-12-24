#!/bin/bash
# 4 條件 × 3 seed；同時跑 $JOBS 個。已完成的會跳過，中斷的會續跑。
cd "$(dirname "$0")/../.."
export POP909_ROOT=${POP909_ROOT:-$HOME/data/POP909-Dataset/POP909} OMP_NUM_THREADS=1
PY=$HOME/.venvs/humnoise/bin/python; R=runs/hum_noise; export PY R
mkdir -p $R/logs
one(){ n=$1_s$2; [ -f $R/logs/$n.done ] && exit 0
  $PY src/train_v3.py --chord rel --theta $R/theta/$1.json --seed $2 --name $n --out $R/models --workers 2 --resume >> $R/logs/$n.log 2>&1 && touch $R/logs/$n.done || echo "失敗 $n"; }
export -f one
for s in 0 1 2; do for c in none random hand fitted; do echo $c $s; done; done | xargs -P ${JOBS:-3} -L1 bash -c 'one $0 $1'
ls $R/logs/*.done | wc -l
