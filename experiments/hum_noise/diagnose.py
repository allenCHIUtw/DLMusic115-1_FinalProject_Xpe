"""事後診斷（不在 PLAN.md 內，屬探索性）。
A. 同曲測試：POP909 test 視窗，哼唱＝該段自己的旋律＋擬合 θ 的走音（σ=0/0.5/1）。旋律對原曲的逐格正確率（不移調）、mel NLL。
B. 真人哼唱先吸附到半音再送進模型；微調只從哼唱本身估計（不看標註）。
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
from evaluate import (CS, MEL, STEPS_PER_BAR, POP909HumInfilling, best_segment, diff_ci, grid, hum_acc, hum_features,
                      infill, list_pairs, load_model, mean, sounding)
from Models.hum_chord_transformer_v3 import ce_loss
dev = "cuda"; OUT = ROOT / "runs/hum_noise"


def snap(p):
    v = np.isfinite(p)
    if not v.any(): return p
    off = np.angle(np.exp(2j * np.pi * p[v]).mean()) / (2 * np.pi)
    return np.where(v, np.round(p - off), np.nan)


def gen(model, X, hum):
    g = torch.Generator(dev).manual_seed(0); o = []
    for i in range(0, len(hum), 128):
        z = slice(i, i + 128); t = torch.ones(len(hum[z]), dtype=torch.bool, device=dev)
        o.append(infill(model, X["x"][z], X["mask"][z], X["chord"][z], hum[z], t, t, 0.8, g))
    return torch.cat(o).cpu().numpy()


def main():
    theta = json.loads((OUT / "theta/fitted.json").read_text()); res = {"A": {}, "B": {}}
    sets = {}
    for sg in (0.0, 0.5, 1.0):
        ds = POP909HumInfilling("test", theta=theta, sigma=sg)
        it = [ds[i] for i in range(len(ds))]
        sets[sg] = {k: torch.stack([x[k] for x in it]).to(dev) for k in it[0]}
    songs = [x[0] for x in ds.items]
    # B 的配對：和 evaluate.py 相同的順序
    with ProcessPoolExecutor(6) as ex: G = list(ex.map(grid, list_pairs(split="TEST"), chunksize=4))
    ds = POP909HumInfilling("test", sigma=0.0); rng = np.random.default_rng(0)
    pool = {m: [i for i in rng.permutation(len(ds)) if ds.items[i][3][1] == m] for m in ds.mask_bars}
    used = dict.fromkeys(pool, 0); T = {k: [] for k in ("x", "mask", "chord", "snap")}; M = []; rule = []
    for name, g in G:
        for m in sorted(pool, reverse=True):
            L = m * STEPS_PER_BAR; s = best_segment(g["tokens"], g["pitch"], L)
            if s is None: continue
            item = ds[pool[m][used[m] % len(pool[m])]]; used[m] += 1; msk = item["mask"].numpy()
            q = snap(g["pitch"][s:s + L]); seg = g["tokens"][s:s + L]; r = sounding(seg)
            h = np.zeros((len(msk), 3), np.float32); h[msk] = hum_features(q, g["onset"][s:s + L])
            T["snap"].append(torch.from_numpy(h)); [T[k].append(item[k]) for k in ("x", "mask", "chord")]
            d = (q - r)[np.isfinite(q) & (r >= 0)]
            rule.append((max((int((d == k).sum()) for k in np.unique(d)), default=0), int((r >= 0).sum())))
            M.append((name.split("_")[1], seg)); break
    X = {k: torch.stack(v).to(dev) for k, v in T.items()}; tunes = [m[0] for m in M]
    res["B"]["rule_no_oracle_tuning"] = mean(np.array(rule, float)); print("規則吸附（微調只看哼唱）", res["B"], flush=True)
    A, Bm = {}, {}
    for c in CS:
        for s in range(3):
            model, _ = load_model(OUT / f"models/{c}_s{s}", dev)
            for sg, S in sets.items():
                q = gen(model, S, S["hum"]); rows = []
                for b in range(len(q)):
                    mk = S["mask"][b].cpu().numpy(); a, t = sounding(q[b][mk, MEL]), sounding(S["target"][b].cpu().numpy()[mk, MEL])
                    rows.append((int(((a == t) & (t >= 0)).sum()), int((t >= 0).sum())))
                A[c, s, sg] = np.array(rows, float); nll = n = 0
                with torch.no_grad():
                    for i in range(0, len(q), 128):
                        z = slice(i, i + 128); t = torch.ones(len(S["x"][z]), dtype=torch.bool, device=dev)
                        with torch.autocast(dev, dtype=torch.bfloat16):
                            lg = model(S["x"][z], S["mask"][z], S["chord"][z], S["hum"][z], t, t, select=S["mask"][z])
                        k = int(S["mask"][z].sum()); nll += ce_loss(lg, S["target"][z], S["mask"][z])[1][0].item() * k; n += k
                res["A"].setdefault(f"{c} σ={sg}", []).append([mean(A[c, s, sg]), nll / n])
            q = gen(model, X, X["snap"])
            Bm[c, s] = np.array([hum_acc(q[b][T["mask"][b].numpy(), MEL], M[b][1])[0] for b in range(len(M))], float)
            res["B"].setdefault(f"snap→{c}", []).append(mean(Bm[c, s]))
        print(c, {k: np.round(np.mean(v, 0), 3).tolist() for k, v in res["A"].items() if k.startswith(c)}, "snap", np.round(res["B"][f"snap→{c}"], 3), flush=True)
    for sg in sets:
        for x, y in (("fitted", "none"), ("fitted", "random"), ("fitted", "hand")):
            d = diff_ci(sum(A[x, s, sg] for s in range(3)), songs, sum(A[y, s, sg] for s in range(3)), songs)
            res["A"][f"{x}-{y} σ={sg}"] = d; print(x, y, sg, d, [round(mean(A[x, s, sg]) - mean(A[y, s, sg]), 3) for s in range(3)])
    (OUT / "diagnose.json").write_text(json.dumps(res, indent=2, default=float, ensure_ascii=False))


if __name__ == "__main__": main()
