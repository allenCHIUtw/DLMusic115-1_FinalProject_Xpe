"""延遲校正與速度估計，規則見 PLAN.md。沿用 experiments/align/evaluate.py 的配對、抽樣與統計，只換格點來源。

HUMTRANS_ROOT=~/data/HumTrans python experiments/align_calib/evaluate.py --split VALID --conds a_c clean_c --out runs/align_calib/VALID.json
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import experiments.align.evaluate as base
from dataloader.hum_degrade_v3 import quantize_f0
from dataloader.humtrans_v3 import extract_f0, hum_grid, list_pairs

TRAIN_ROOT = Path(os.environ.get("HUMTRANS_FULL", Path.home() / "data/HumTrans_full"))
CALIB = ROOT / "runs/align_calib/calib.json"
BPMS = np.exp(np.arange(np.log(50), np.log(125), 0.004))
old_prep, CAL = base.prep, {}


def comb_step(onsets):
    """能量起音 -> 16 分格秒數：找讓起音最集中在 16 分、8 分、4 分格上的速度；弱先驗中心 95 BPM。"""
    on = np.asarray(onsets, float)
    if len(on) < 5: return 60 / 95 / 4
    r = lambda k: np.abs(np.exp(2j * np.pi * on[None] * (BPMS[:, None] / 60 * k)).mean(1))
    score = r(4) + r(2) + 0.5 * r(1) - 0.05 * (np.log(BPMS / 95) / 0.22) ** 2
    return 60 / float(BPMS[score.argmax()]) / 4


def clip_lag(p):
    try: return hum_grid(p[1], p[2])["lag"]
    except Exception: return None


def build_calib(n=30):
    """每位歌手從 TRAIN 隨機取 n 段，記錄 best_lag（校正段的標註是已知的指定旋律）。"""
    rng, by = np.random.default_rng(0), {}
    for p in list_pairs(TRAIN_ROOT, "TRAIN"): by.setdefault(p[0].split("_")[0], []).append(p)
    out = {}
    with ProcessPoolExecutor(6) as ex:
        for s, ps in sorted(by.items()):
            pick = [ps[i] for i in rng.permutation(len(ps))[:n]]
            out[s] = [x for x in ex.map(clip_lag, pick) if x is not None]
    CALIB.parent.mkdir(parents=True, exist_ok=True); CALIB.write_text(json.dumps(out, indent=1))
    return out


def prep(p):
    name, g = old_prep(p)
    if not isinstance(g, str):
        c = CAL[name.split("_")[0]]
        g["cal5"], g["cal30"] = float(np.median(c[:5])), float(np.median(c))
        g["comb"] = comb_step(extract_f0(p[1])["onsets"])
    return name, g


def grid_for(g, s, L, how):
    step = {"tempoest": g["step_est"], "comb": g["comb"], "combcal5": g["comb"]}.get(how, g["step"])
    lag = {"oracle": g["lag"], "cal5": g["cal5"], "combcal5": g["cal5"], "cal30": g["cal30"]}.get(how, base.LAGFIX)
    t = np.arange(-1, L + 1) * step + g["edges"][s] + lag
    q, o = quantize_f0(np.nan_to_num(g["f0m"]), g["voiced"], g["times"], t, onset_times=g["onsets_t"])
    return q[1:], o[1:]


if __name__ == "__main__":
    CAL.update(json.loads(CALIB.read_text()) if CALIB.exists() else build_calib())
    print("每人延遲（5 段／30 段）", {s: (round(float(np.median(c[:5])), 2), round(float(np.median(c)), 2)) for s, c in CAL.items()})
    base.prep, base.grid_for = prep, grid_for
    base.MAIN = ["oracle", "lagfix", "cal5", "cal30", "tempoest", "comb", "combcal5"]
    base.DIFFS = [("cal5", "lagfix"), ("combcal5", "tempoest"), ("comb", "tempoest"), ("cal5", "oracle"), ("combcal5", "oracle"), ("cal30", "cal5")]
    base.main()
