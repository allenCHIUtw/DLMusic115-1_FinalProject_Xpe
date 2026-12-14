T=runs/hum_fit_v3/fit.json
mkdir -p runs/logs_v3
nohup python src/train_v3.py --chord abs --theta $T --workers 4 > runs/logs_v3/abs_thfit.log 2>&1 &
nohup python src/train_v3.py --chord rel --theta $T --lam-max 0 --workers 4 > runs/logs_v3/rel_lam0_thfit.log 2>&1 &
nohup python src/train_v3.py --chord rel --theta $T --holdout-keys 2 6 11 --workers 4 > runs/logs_v3/rel_hold_thfit.log 2>&1 &
nohup python src/train_v3.py --chord abs --theta $T --holdout-keys 2 6 11 --workers 4 > runs/logs_v3/abs_hold_thfit.log 2>&1 &