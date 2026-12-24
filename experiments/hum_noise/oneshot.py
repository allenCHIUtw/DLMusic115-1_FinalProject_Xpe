"""事後診斷 2：一次解碼（單次 forward，旋律取 argmax），輸入和訓練時一致。對照 evaluate.py 的由左到右抽樣。"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch
from diagnose import *


@torch.no_grad()
def oneshot(model, X, hum):
    out = X["x"].clone()
    for i in range(0, len(hum), 128):
        z = slice(i, i + 128); t = torch.ones(len(hum[z]), dtype=torch.bool, device=dev); mk = X["mask"][z]
        with torch.autocast(dev, dtype=torch.bfloat16):
            lg = model(X["x"][z], mk, X["chord"][z], hum[z], t, t, select=mk)
        part = out[z]; col = part[..., MEL].clone(); col[mk] = lg[MEL].argmax(-1); part[..., MEL] = col; out[z] = part
    return out.cpu().numpy()


def main():
    theta = json.loads((OUT / "theta/fitted.json").read_text()); sets = {}
    for sg in (0.0, 0.5, 1.0):
        ds = POP909HumInfilling("test", theta=theta, sigma=sg); it = [ds[i] for i in range(len(ds))]
        sets[sg] = {k: torch.stack([x[k] for x in it]).to(dev) for k in it[0]}
    songs = [x[0] for x in ds.items]
    with ProcessPoolExecutor(6) as ex: G = list(ex.map(grid, list_pairs(split="TEST"), chunksize=4))
    ds = POP909HumInfilling("test", sigma=0.0); rng = np.random.default_rng(0)
    pool = {m: [i for i in rng.permutation(len(ds)) if ds.items[i][3][1] == m] for m in ds.mask_bars}
    used = dict.fromkeys(pool, 0); T = {k: [] for k in ("x", "mask", "chord", "real", "snap")}; M = []
    for name, g in G:
        for m in sorted(pool, reverse=True):
            L = m * STEPS_PER_BAR; s = best_segment(g["tokens"], g["pitch"], L)
            if s is None: continue
            item = ds[pool[m][used[m] % len(pool[m])]]; used[m] += 1; msk = item["mask"].numpy(); p = g["pitch"][s:s + L]
            for k, v in (("real", p), ("snap", snap(p))):
                h = np.zeros((len(msk), 3), np.float32); h[msk] = hum_features(v, g["onset"][s:s + L]); T[k].append(torch.from_numpy(h))
            [T[k].append(item[k]) for k in ("x", "mask", "chord")]; M.append((name.split("_")[1], g["tokens"][s:s + L])); break
    X = {k: torch.stack(v).to(dev) for k, v in T.items()}; tunes = [m[0] for m in M]; R = {}; res = {"table": {}, "diff": {}}
    for c in CS:
        for s in range(3):
            model, _ = load_model(OUT / f"models/{c}_s{s}", dev)
            for sg, S in sets.items():
                q = oneshot(model, S, S["hum"]); rows = []
                for b in range(len(q)):
                    mk = S["mask"][b].cpu().numpy(); a, t = sounding(q[b][mk, MEL]), sounding(S["target"][b].cpu().numpy()[mk, MEL])
                    rows.append((int(((a == t) & (t >= 0)).sum()), int((t >= 0).sum())))
                R[c, s, f"同曲 σ={sg}"] = np.array(rows, float)
            for h in ("real", "snap"):
                q = oneshot(model, X, X[h])
                R[c, s, h] = np.array([hum_acc(q[b][T["mask"][b].numpy(), MEL], M[b][1])[0] for b in range(len(M))], float)
    for k in [f"同曲 σ={x}" for x in sets] + ["real", "snap"]:
        u = songs if k.startswith("同曲") else tunes
        res["table"][k] = {c: [mean(R[c, s, k]) for s in range(3)] for c in CS}; print(k, {c: np.round(v, 3).tolist() for c, v in res["table"][k].items()})
        for x, y in (("fitted", "none"), ("fitted", "random"), ("fitted", "hand")):
            d = diff_ci(sum(R[x, s, k] for s in range(3)), u, sum(R[y, s, k] for s in range(3)), u); res["diff"][f"{x}-{y} {k}"] = d
            print("   ", x, "-", y, round(d["diff"], 3), np.round(d["ci95"], 3).tolist())
    (OUT / "oneshot.json").write_text(json.dumps(res, indent=2, default=float, ensure_ascii=False))


if __name__ == "__main__": main()
