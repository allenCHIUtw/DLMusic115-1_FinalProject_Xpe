"""節奏對齊測試，規則見 PLAN.md。  python experiments/align/evaluate.py --split VALID --sens --out runs/align/VALID.json"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dataloader.hum_degrade_v3 import hum_features, quantize_f0
from dataloader.hum_snap import snap_hum
from dataloader.humtrans_v3 import best_segment, extract_f0, hum_grid, list_pairs, load_audio
from dataloader.POPloader_v3 import MEL, STEPS_PER_BAR, POP909HumInfilling
from Models.hum_chord_transformer_v3 import load_model
from src.generate_v3 import infill
from src.real_hum_v3 import hum_acc
from src.validate import diff_ci, mean
from src.validate_v3 import chord_tone_ratio, sounding

LAGFIX = 0.18       # TRAIN 300 段 best_lag 的中位數（--lag-stats）
MAIN = ["oracle", "lag0", "lagfix", "lagest", "tempoest"]
DIFFS = [("lag0", "oracle"), ("lagfix", "oracle"), ("lagest", "oracle"), ("tempoest", "oracle"), ("lagfix", "lag0"), ("lagest", "lagfix")]
SENS = [f"shift{k:+d}" for k in (-2, -1, 1, 2, 4)] + [f"tempo{k:+d}" for k in (-5, -2, 2, 5)]


def est_lag(onsets, step):
    """起音相對 16 分格的平均相位 → 位移；取離 LAGFIX 最近的那個。起音太散（R < 0.3）就用 LAGFIX。"""
    if len(onsets) < 4: return LAGFIX
    z = np.exp(2j * np.pi * np.asarray(onsets) / step).mean()
    if abs(z) < 0.3: return LAGFIX
    d = (np.angle(z) / (2 * np.pi) * step - LAGFIX + step / 2) % step - step / 2
    return LAGFIX + d


def est_step(wav):
    import librosa, scipy.stats
    y = load_audio(wav)
    bpm = librosa.feature.tempo(y=y, sr=16000, hop_length=160, prior=scipy.stats.lognorm(s=0.4, scale=95))[0]
    return 60 / float(bpm) / 4


def prep(p):
    name, wav, mid = p
    try: g = hum_grid(wav, mid)
    except Exception as e: return name, repr(e)
    on = np.asarray(extract_f0(wav)["onsets"])
    e, step = g["edges"], float(np.median(np.diff(g["edges"])))
    g["step"], g["onsets_t"], g["est"], g["step_est"] = step, on, est_lag(on, step), est_step(wav)
    return name, g


def grid_for(g, s, L, how):
    """該段 L 格的 (pitch, onset)。前面多算 1 格當前文，讓第一格的起音判斷和整段量化時一致。"""
    e, lag, step = g["edges"], g["lag"], g["step"]
    t = np.arange(-1, L + 1) * step + e[s]           # 無速度誤差時就是 e[s-1 : s+L+1]（HumTrans 速度固定）
    if how == "lag0": t = t
    elif how == "lagfix": t = t + LAGFIX
    elif how == "lagest": t = t + g["est"]
    elif how == "tempoest": t = np.arange(-1, L + 1) * g["step_est"] + e[s] + LAGFIX
    elif how.startswith("shift"): t = t + lag + int(how[5:]) * step
    elif how.startswith("tempo"): t = np.arange(-1, L + 1) * step * (1 + int(how[5:]) / 100) + e[s] + lag
    else: t = t + lag
    q, o = quantize_f0(np.nan_to_num(g["f0m"]), g["voiced"], g["times"], t, onset_times=g["onsets_t"])
    return q[1:], o[1:]


def acc_shift(gen, ref, k=4):
    """整體前後移最多 k 格後最好的 hum_acc（分母不變）。"""
    best, n = 0, hum_acc(gen, ref)[0][1]
    g, r = sounding(gen), sounding(ref)
    for d in range(-k, k + 1):
        a, b = (g[d:], r[:len(r) - d]) if d >= 0 else (g[:d], r[-d:])
        x = (a - b)[(a >= 0) & (b >= 0)]
        if len(x): best = max(best, int(np.unique(x, return_counts=True)[1].max()))
    return best, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["TRAIN", "VALID", "TEST"], required=True); ap.add_argument("--limit", type=int)
    ap.add_argument("--models", type=Path, default=ROOT / "runs/clean_c/models")
    ap.add_argument("--conds", nargs="+", default=["clean_c", "a_c"]); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sens", action="store_true"); ap.add_argument("--lag-stats", action="store_true")
    ap.add_argument("--out", type=Path); a = ap.parse_args()
    with ProcessPoolExecutor(6) as ex: G = list(ex.map(prep, list_pairs(split=a.split, limit=a.limit), chunksize=4))
    ok = [g for _, g in G if not isinstance(g, str)]
    if a.lag_stats:
        lag, st, est, se = (np.array([g[k] for g in ok]) for k in ("lag", "step", "est", "step_est"))
        print(len(ok), "best_lag 中位數", np.median(lag))
        for n, x in (("lag0", 0 * lag), ("lagfix", 0 * lag + LAGFIX), ("lagest", est)):
            d = np.abs(x - lag) / st; print(f"  {n}: |誤差| 中位 {np.median(d):.2f} 格，≤0.5 格 {np.mean(d<=.5):.2f}，>2 格 {np.mean(d>2):.2f}")
        r = se / st; print("  速度估計 誤差≤4%:", np.mean(abs(r - 1) < .04).round(2), "倍／半速:", np.mean((abs(r-2)<.08)|(abs(r-.5)<.02)).round(2))
        return
    ds = POP909HumInfilling({"VALID": "val", "TEST": "test"}[a.split], sigma=0.0); rng = np.random.default_rng(0)      # 配對同 hum_noise/evaluate.py
    pool = {m: [i for i in rng.permutation(len(ds)) if ds.items[i][3][1] == m] for m in ds.mask_bars}; used = dict.fromkeys(pool, 0)
    hows = MAIN + (SENS if a.sens else []); T = {k: [] for k in ("x", "mask", "chord", "ref", *hows)}; M = []; diff_cells = cells = 0
    for name, g in G:
        if isinstance(g, str): continue
        for m in sorted(pool, reverse=True):
            L = m * STEPS_PER_BAR; s = best_segment(g["tokens"], g["pitch"], L)
            if s is None: continue
            it = ds[pool[m][used[m] % len(pool[m])]]; used[m] += 1; msk = it["mask"].numpy()
            for h in ("ref", *hows):
                q, o = (g["pitch"][s:s + L], g["onset"][s:s + L]) if h == "ref" else grid_for(g, s, L, h)
                f = np.zeros((len(msk), 3), np.float32); f[msk] = hum_features(q, o); T[h].append(torch.from_numpy(f))
            diff_cells += int((np.abs(T["ref"][-1] - T["oracle"][-1]) > 1e-3).any(1).sum()); cells += L
            for k in ("x", "mask", "chord"): T[k].append(it[k])
            M.append((name, g["tokens"][s:s + L])); break
    B, tunes = len(M), [n.split("_")[1] for n, _ in M]
    print(f"{a.split} {B} 段；重算的 oracle 與原流程不同的格數 {diff_cells}/{cells}", flush=True)
    dev = "cuda"; X = {k: torch.stack(v).to(dev) for k, v in T.items()}
    for h in hows: X[h] = snap_hum(X[h], X["mask"])
    R, rule = {}, {}
    for h in hows:
        f = X[h].cpu().numpy(); acc = []
        for b in range(B):
            z = f[b][T["mask"][b].numpy()]; r = sounding(M[b][1]); d = (z[:, 0].round() - r)[(z[:, 1] > 0) & (r >= 0)]
            acc.append((int(np.unique(d, return_counts=True)[1].max()) if len(d) else 0, int((r >= 0).sum())))
        rule[h] = mean(np.array(acc, float))
    for c in a.conds:
        for sd in a.seeds:
            model, _ = load_model(a.models / f"{c}_s{sd}", dev)
            for h in hows + ["nohum"]:
                gen = torch.Generator(dev).manual_seed(0); seq = []
                for i in range(0, B, 128):
                    z = slice(i, i + 128); n = len(X["x"][z])
                    seq.append(infill(model, X["x"][z], X["mask"][z], X["chord"][z], X["oracle" if h == "nohum" else h][z],
                                      torch.ones(n, dtype=torch.bool, device=dev), torch.full((n,), h != "nohum", device=dev), 0.8, gen))
                seq = torch.cat(seq).cpu().numpy(); r = {k: [] for k in ("acc", "shift", "chord")}
                for b in range(B):
                    msk = T["mask"][b].numpy(); q = seq[b][msk, MEL]
                    r["acc"].append(hum_acc(q, M[b][1])[0]); r["shift"].append(acc_shift(q, M[b][1]))
                    r["chord"].append(chord_tone_ratio(seq[b], msk, T["chord"][b].numpy()))
                R[c, sd, h] = {k: np.array(v, float) for k, v in r.items()}
            print(c, sd, {h: round(mean(R[c, sd, h]["acc"]), 3) for h in hows + ["nohum"]}, flush=True)
    P = lambda c, h, k: sum(R[c, s, h][k] for s in a.seeds)
    res = {"n": B, "tunes": len(set(tunes)), "rule": rule, "table": {}, "diff": {}}
    for c in a.conds:
        res["table"][c] = {h: {k: mean(P(c, h, k)) for k in ("acc", "shift", "chord")} | {"per_seed": [mean(R[c, s, h]["acc"]) for s in a.seeds]} for h in hows + ["nohum"]}
        for x, y in DIFFS:
            d = diff_ci(P(c, x, "acc"), tunes, P(c, y, "acc"), tunes); d["per_seed"] = [mean(R[c, s, x]["acc"]) - mean(R[c, s, y]["acc"]) for s in a.seeds]
            res["diff"][f"{c}: {x}-{y}"] = d
    if a.out: a.out.write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False))
    print("規則吸附", {k: round(v, 3) for k, v in rule.items()})
    for c, t in res["table"].items():
        for h, v in t.items(): print(f"  {c:8s}{h:10s} acc {v['acc']:.3f}  shift {v['shift']:.3f}  chord {v['chord']:.3f}", [round(x, 3) for x in v["per_seed"]])
    for k, v in res["diff"].items(): print(f"  {k:26s}{v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]", [round(x, 3) for x in v["per_seed"]])


if __name__ == "__main__":
    main()
