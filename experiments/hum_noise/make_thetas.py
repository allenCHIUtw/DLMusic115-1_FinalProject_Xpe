"""產生四種條件的 θ。random 的單音誤差 sd 用二分法調到和真人 TRAIN 的 err_mean 相同。"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from dataloader.hum_degrade_v3 import DEFAULT_THETA
from dataloader.humtrans_v3 import list_pairs, midi_grid
from fit_degrade_v3 import simulate_stats

out = ROOT / "runs/hum_noise/theta"; out.mkdir(parents=True, exist_ok=True)
fit = json.loads((ROOT / "runs/hum_noise/fit/fit.json").read_text())
zero = {k: (v if k in ("transpose", "drift_steps") else 0.0) for k, v in DEFAULT_THETA.items()}
tokens = [t for _, _, m in list_pairs(split="TRAIN") if len(t := midi_grid(m)[1])]
target, lo, hi = fit["real"]["err_mean"], 0.0, 6.0
for _ in range(20):
    mid = (lo + hi) / 2
    e = simulate_stats(tokens, {**zero, "note": mid}, 1.0)["err_mean"]
    lo, hi = (mid, hi) if e < target else (lo, mid)
th = {"none": zero, "random": {**zero, "note": mid}, "hand": dict(DEFAULT_THETA), "fitted": fit["theta"]}
for k, t in th.items():
    (out / f"{k}.json").write_text(json.dumps(t, indent=2))
    print(f"{k:7s}", {a: round(b, 3) for a, b in simulate_stats(tokens, t, 1.0).items()})
print(f"{'real':7s}", {a: round(b, 3) for a, b in fit["real"].items()})
print("random note sd =", round(mid, 3))
