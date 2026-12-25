"""方式 B（A 曲挖空、放進 B 曲哼唱）的 FMD 與 ACS 信賴區間：以 B 曲（HumTrans 曲目，共 25 首）為單位重抽。

讀 sota_compare.py --fmd 存下的 CLaMP 2 特徵（<out>/clamp2_{full,gap}.npz），不重算特徵，所以只需要 frechet_music_distance 套件裡的 shrinkage 估計。
報告用 60 次重抽；次數少，信賴區間只能當粗估。

    ~/.venvs/fmd/bin/python experiments/paper_metrics/fmd_boot.py --out runs/sota_compare \\
        --axb runs/paper_metrics_v5_cl/gen_pop909_cl_free0.npz --boot 60          -> <out>/fmd_ci_full.json、fmd_ci_gap.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

SYSTEMS = ("original", "rule", "v5a2_hum", "v5a3_hum", "a_c_hum", "v5a3_nohum", "v5a2_nohum")
PAIRS = (("v5a3_hum", "v5a2_hum"), ("v5a3_hum", "a_c_hum"), ("v5a2_hum", "a_c_hum"), ("v5a3_hum", "rule"), ("v5a2_hum", "rule"),
         ("v5a3_hum", "original"), ("v5a2_hum", "original"), ("v5a3_hum", "v5a3_nohum"), ("v5a2_hum", "v5a2_nohum"))


def half(S):
    w, v = np.linalg.eigh(S)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def main(a):
    from frechet_music_distance.gaussian_estimators.utils import get_estimator_by_name
    est = get_estimator_by_name("shrinkage")
    tune = np.array([n.split("_")[1] for n in np.load(a.axb)["names"]])          # 錄音名 F01_0386_0001_1_D -> 曲目 0386
    U = np.unique(tune)
    idx = {u: np.flatnonzero(tune == u) for u in U}
    for scope in a.scopes:
        z = np.load(a.out / f"clamp2_{scope}.npz")
        ks = [k for k in SYSTEMS if k in z.files]
        mu, S = est.estimate_parameters(z["_ref"])
        H = half(S)

        def fmd(x):
            m, T = est.estimate_parameters(x)
            return ((mu - m) ** 2).sum() + np.trace(S) + np.trace(T) - 2 * np.sqrt(np.clip(np.linalg.eigvalsh(H @ T @ H), 0, None)).sum()

        point = {k: fmd(z[k]) for k in ks}
        print(scope, {k: round(float(v), 2) for k, v in point.items()}, flush=True)
        unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
        o = unit(z["original"])
        acs = {k: (unit(z[k]) * o).sum(1) for k in ks}                           # ACS：和同一段 A 原曲的 CLaMP 2 餘弦相似度
        rng, B, A = np.random.default_rng(0), {k: [] for k in ks}, {k: [] for k in ks}
        for _ in range(a.boot):
            i = np.concatenate([idx[u] for u in rng.choice(U, len(U))])
            for k in ks:
                B[k].append(fmd(z[k][i]))
                A[k].append(acs[k][i].mean())
        res = {}
        for x, y in PAIRS:
            if x not in point or y not in point:
                continue
            r = {"fmd": float(point[x] - point[y]), "fmd_ci": np.percentile(np.subtract(B[x], B[y]), [2.5, 97.5]).tolist(),
                 "acs": float(acs[x].mean() - acs[y].mean()), "acs_ci": np.percentile(np.subtract(A[x], A[y]), [2.5, 97.5]).tolist()}
            res[f"{scope} {x}-{y}"] = r
            print(scope, x, "-", y, "FMD %+.2f [%+.2f,%+.2f]" % (r["fmd"], *r["fmd_ci"]), "ACS %+.4f [%+.4f,%+.4f]" % (r["acs"], *r["acs_ci"]), flush=True)
        (a.out / f"fmd_ci_{scope}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="sota_compare.py 用過的資料夾（裡面要有 clamp2_full.npz、clamp2_gap.npz）")
    p.add_argument("--axb", type=Path, required=True, help="evaluate_v5.py 存下的 gen_pop909_cl_free0.npz（用來知道每段屬於哪一首 B 曲）")
    p.add_argument("--scopes", nargs="+", default=["full", "gap"])
    p.add_argument("--boot", type=int, default=60)
    main(p.parse_args())
