"""讀 <out>/gen/*.npy，算 H、GS、D、和原曲的差、F1、空段比例；以歌為單位重抽（bootstrap）算 95% 信賴區間與成對差異（Holm 校正）。 -> <out>/metrics.json

    POP909_ROOT=… POP909_CL_ROOT=… python evaluate.py
"""
import json
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common as C

BETTER = {"dH": -1, "dGS": -1, "D_per": -1, "F1": 1}                                        # -1 = 越低越好。D 會偏好音少的輸出，所以用 D_per 檢定


def _work(a):
    k, G, X = a
    return k, C.rows(G, X)


def main():
    _, X, songs = C.testset()
    jobs = [(re.fullmatch(r"(.+)_s(\d+)", p.stem).groups(), np.load(p)) for p in sorted((C.OUT / "gen").glob("*_s*.npy"))]
    jobs = [((k, int(s)), g, X) for (k, s), g in jobs] + [((k, 0), g, X) for k, g in C.baselines(X, songs).items()]
    assert all(len(g) == len(X) for _, g, _ in jobs)
    R = {}
    with ProcessPoolExecutor(4) as ex:
        for (k, s), r in ex.map(_work, jobs):
            R.setdefault(k, {})[s] = r
    M = {k: np.mean([v[s] for s in sorted(v)], 0) for k, v in R.items()}                    # 先對種子平均，每段一個值
    U, inv = np.unique(songs, return_inverse=True)
    n = np.bincount(inv).astype(float)
    W = np.random.default_rng(0).multinomial(len(U), np.full(len(U), 1 / len(U)), 5000)      # 每次重抽每首歌被抽到幾次
    boot = lambda v: (W @ np.stack([np.bincount(inv, v[:, j]) for j in range(v.shape[1])], 1)) / (W @ n)[:, None]
    out = {"n": len(X), "songs": len(U), "cols": C.COLS, "systems": {}, "tests": []}
    for k, m in M.items():
        b = boot(m)
        out["systems"][k] = {c: {"mean": m[:, j].mean(), "sd": R[k][min(R[k])][:, j].std(), "ci": np.percentile(b[:, j], [2.5, 97.5]).tolist(),
                                 "seed_sd": float(np.std([r[:, j].mean() for r in R[k].values()]))} for j, c in enumerate(C.COLS)} | {"seeds": len(R[k])}
    for block, o, e in [(k, o, e) for k, (O, E) in C.BLOCKS.items() for o in O for e in E]:
        if e in M and o in M:
            b = boot(M[o] - M[e])
            for c in BETTER:
                j = C.COLS.index(c)
                d, t = (M[o] - M[e])[:, j].mean(), b[:, j]
                p = min(1.0, 2 * (1 + min((t <= 0).sum(), (t >= 0).sum())) / (1 + len(t)))
                out["tests"].append({"block": block, "ours": o, "other": e, "metric": c, "diff": d, "ci": np.percentile(t, [2.5, 97.5]).tolist(), "p": p})
    q, prev = sorted(out["tests"], key=lambda t: t["p"]), 0
    for i, t in enumerate(q):
        prev = t["p_holm"] = max(prev, min(1.0, t["p"] * (len(q) - i)))
        t["ours_better"] = bool(np.sign(t["diff"]) == BETTER[t["metric"]])
    (C.OUT / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez_compressed(C.OUT / "rows.npz", songs=songs, **{f"{k}/{s}": r for k, v in R.items() for s, r in v.items()})
    print(f"{len(X)} 段、{len(U)} 首；平均 ± 段落間標準差")
    print(f"{'':14s}" + "".join(f"{c:>15s}" for c in C.COLS))
    for k, v in out["systems"].items():
        print(f"{k:14s}" + "".join(f"{v[c]['mean']:9.3f}±{v[c]['sd']:5.2f}" for c in C.COLS))
    for t in out["tests"]:
        print(f"{t['block']} {t['ours']} - {t['other']:12s} {t['metric']:7s} {t['diff']:+8.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] p_holm={t['p_holm']:.4f} {'Ours 較好' if t['ours_better'] else '對方較好'}")


if __name__ == "__main__":
    main()
