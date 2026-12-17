"""真人哼唱測試：所有模型用同一批（HumTrans TEST 錄音 × POP909 test 視窗）。規則見 PLAN.md。"""
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dataloader.hum_degrade_v3 import hum_features
from dataloader.humtrans_v3 import best_segment, clean_grid, hum_grid, list_pairs
from dataloader.POPloader_v3 import HOLD, MEL, STEPS_PER_BAR, POP909HumInfilling
from Models.hum_chord_transformer_v3 import load_model
from src.generate_v3 import CONDS, infill
from src.real_hum_v3 import hum_acc
from src.validate import diff_ci, mean, seam_jumps
from src.validate_v3 import chord_tone_ratio, sounding

CS = ("none", "random", "hand", "fitted")


def grid(p):
    try: return p[0], hum_grid(p[1], p[2])
    except Exception as e: return p[0], repr(e)


def snap_acc(pitch, seg):
    """規則吸附：試 20 種微調，四捨五入到半音，取最好的（偏樂觀的參考線）。"""
    r = sounding(seg)
    best = (0, 0)
    for o in np.arange(0, 1, .05):
        g = np.where(np.isfinite(pitch), np.round(np.nan_to_num(pitch) + o), -999)
        d = (g - r)[(g > -999) & (r >= 0)]
        n = max((int((d == k).sum()) for k in np.unique(d)), default=0)
        best = max(best, (n, int((r >= 0).sum())))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, default=ROOT / "runs/hum_noise/models")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--f0-only", action="store_true")
    ap.add_argument("--split", default="TEST", choices=["VALID", "TEST"], help="HumTrans 切分；POP909 視窗用對應的 val／test")
    ap.add_argument("--conds", nargs="+", default=list(CS), help="模型資料夾名稱（不含 _s<seed>）")
    ap.add_argument("--diffs", nargs="*", default=["fitted:none", "fitted:random", "fitted:hand", "random:none", "hand:random"])
    ap.add_argument("--out", type=Path, default=ROOT / "runs/hum_noise/results.json")
    a = ap.parse_args()
    pairs = list_pairs(split=a.split, limit=a.limit)
    with ProcessPoolExecutor(a.jobs) as ex:
        G = list(ex.map(grid, pairs, chunksize=4))
    bad = [g for g in G if isinstance(g[1], str)]
    print(f"{a.split} {len(G)} 段，讀取失敗 {len(bad)} {bad[:2]}", flush=True)
    if a.f0_only: return
    ds = POP909HumInfilling({"VALID": "val", "TEST": "test"}[a.split], sigma=0.0)
    rng = np.random.default_rng(0)
    pool = {m: [i for i in rng.permutation(len(ds)) if ds.items[i][3][1] == m] for m in ds.mask_bars}
    used = dict.fromkeys(pool, 0)
    T = {k: [] for k in ("x", "mask", "chord", "real", "clean")}; M = []
    for name, g in G:
        if isinstance(g, str): continue
        for m in sorted(pool, reverse=True):
            L = m * STEPS_PER_BAR
            s = best_segment(g["tokens"], g["pitch"], L)
            if s is None: continue
            item = ds[pool[m][used[m] % len(pool[m])]]; used[m] += 1
            seg, msk = g["tokens"][s:s + L], item["mask"].numpy()
            cp, co = clean_grid(g["tokens"])
            for k, (p, o) in {"real": (g["pitch"], g["onset"]), "clean": (cp, co)}.items():
                h = np.zeros((len(msk), 3), np.float32); h[msk] = hum_features(p[s:s + L], o[s:s + L])
                T[k].append(torch.from_numpy(h))
            for k in ("x", "mask", "chord"): T[k].append(item[k])
            M.append((name, seg, g["pitch"][s:s + L])); break
    tunes = [n.split("_")[1] for n, *_ in M]
    print(f"可用 {len(M)} 段、{len(set(tunes))} 首曲目；視窗池 { {m: len(v) for m, v in pool.items()} }，使用 {used}", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = {k: torch.stack(v).to(dev) for k, v in T.items()}; B = len(M)
    R = {}
    for c in a.conds:
        for s in a.seeds:
            model, _ = load_model(a.models / f"{c}_s{s}", dev)
            for hum, cond in (("real", "both"), ("real", "hum"), ("clean", "both"), ("real", "chord")):
                gen = torch.Generator(dev).manual_seed(0); ch, hu = CONDS[cond]; seq = []
                for i in range(0, B, 128):
                    z = slice(i, i + 128); n = len(X["x"][z])
                    seq.append(infill(model, X["x"][z], X["mask"][z], X["chord"][z], X[hum][z],
                                      torch.full((n,), ch, device=dev), torch.full((n,), hu, device=dev), 0.8, gen))
                seq = torch.cat(seq).cpu().numpy(); r = {k: [] for k in ("hum_acc", "hum_acc_pc", "chord", "jump")}
                for b in range(B):
                    msk = T["mask"][b].numpy(); u, v = hum_acc(seq[b][msk, MEL], M[b][1])
                    r["hum_acc"].append(u); r["hum_acc_pc"].append(v)
                    r["chord"].append(chord_tone_ratio(seq[b], msk, T["chord"][b].numpy()))
                    r["jump"].append(seam_jumps(seq[b][:, MEL], msk))
                R[c, s, hum, cond] = {k: np.array(v, float) for k, v in r.items()}
            print(c, s, {f"{h}/{q}": round(mean(R[c, s, h, q]["hum_acc"]), 4) for h, q in
                         (("real", "both"), ("real", "hum"), ("clean", "both"), ("real", "chord"))}, flush=True)
    pooled = lambda c, h, q, k: sum(R[c, s, h, q][k] for s in a.seeds)
    res = {"n": B, "tunes": len(set(tunes)), "snap": mean(np.array([snap_acc(p, g) for _, g, p in M], float)),
           "table": {}, "diff": {}}
    for c in a.conds:
        res["table"][c] = {f"{h}/{q}": {k: mean(pooled(c, h, q, k)) for k in ("hum_acc", "hum_acc_pc", "chord", "jump")}
                           | {"per_seed": [mean(R[c, s, h, q]["hum_acc"]) for s in a.seeds]}
                           for h, q in (("real", "both"), ("real", "hum"), ("clean", "both"), ("real", "chord"))}
    for x, y in (d.split(":") for d in a.diffs):
        for h, q in (("real", "both"), ("real", "hum"), ("clean", "both")):
            d = diff_ci(pooled(x, h, q, "hum_acc"), tunes, pooled(y, h, q, "hum_acc"), tunes)
            d["per_seed"] = [mean(R[x, s, h, q]["hum_acc"]) - mean(R[y, s, h, q]["hum_acc"]) for s in a.seeds]
            res["diff"][f"{x}-{y} {h}/{q}"] = d
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
