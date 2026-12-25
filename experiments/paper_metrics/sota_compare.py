"""和近期論文對照的指標（補全任務，POP909-CL val）。沿用 evaluate_v5.py 的模型與 A×B 生成結果，不訓練。

MIDI-RWKV（arXiv 2506.13001 表 17，POP909 旋律軌補 2／4 小節）：照公開實作 helloWorld199/MIDIMetrics 重寫
    CP     每格 chroma → 半小節移動平均 → 與原段逐格 cosine 的平均
    GS     實作版：補全段「相鄰小節」的起音型態一致性，1 − 不同格數 / (32 × 小節數)；一小節 32 格
    GS_ref 論文文字版：和原段「對應小節」比，一樣用 32 格
    PCHE   補全段與原段音級熵（log2）的差的絕對值，逐段平均
    F1     音高相同且起音差 ≤ 1/32 音符（我們的格點上 = 同一格），逐段平均
PopMAG（2008.07703 式 D_A；Polyffusion、BeatEdit 的 D_P／D_D／IOI 源頭）：每小節、每聲部的分布重疊面積平均
    音高用 12 音級，音長與 IOI 用 32 級；直方圖用 σ = 1 級的高斯平滑成 PDF（論文沒寫頻寬，這是我們的設定）
FMD（2412.07948）、ACS（Diffugue 用的 CLaMP 2 相似度）：先用 --write-midi 輸出，再用裝有 frechet_music_distance 的環境跑 --fmd

    python sota_compare.py --v5a2 … --v5a3 … --axb runs/paper_metrics_v5_cl/gen_pop909_cl_free0.npz --out runs/sota_compare
    ~/.venvs/fmd/bin/python sota_compare.py --fmd runs/sota_compare
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MEL, BASS, HARM, HOLD, REST, BAR = 0, 1, 2, 128, 129, 16


# ---------------------------------------------------------------- MIDIMetrics（只看旋律軌）

def sounding(col):
    out, cur = np.full(len(col), -1), -1
    for t, v in enumerate(col):
        cur = int(v) if v < HOLD else (cur if v == HOLD else -1)
        out[t] = cur
    return out


def chroma(col):
    s, c = sounding(col), np.zeros((len(col), 12))
    c[np.flatnonzero(s >= 0), s[s >= 0] % 12] = 1
    f = BAR // 2
    return np.array([c[max(0, i - f // 2):i + f // 2].mean(0) for i in range(len(c))])


def cp(gen, ref):
    a, b = chroma(gen), chroma(ref)
    n = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return float(np.where(n > 0, (a * b).sum(1) / np.maximum(n, 1e-12), 0).mean())


def entropy(col):
    p = col[col < HOLD]
    if not len(p):
        return np.nan
    h = np.bincount(p % 12, minlength=12) / len(p)
    return float(-(h[h > 0] * np.log2(h[h > 0])).sum())


def gs_adjacent(col):
    g = (col < HOLD).reshape(-1, BAR)
    return 1 - (g[:-1] != g[1:]).sum() / (2 * BAR * len(g))


def gs_ref(col, ref):
    return 1 - ((col < HOLD) != (ref < HOLD)).sum() / (2 * len(col))


def f1(gen, ref):
    a, b = gen < HOLD, ref < HOLD
    if not a.any() or not b.any():
        return np.nan                                       # 官方實作遇到空的一邊會丟例外、略過
    return float(2 * (a & b & (gen == ref)).sum() / (a.sum() + b.sum()))


# ---------------------------------------------------------------- PopMAG 的 D_A

_x = np.arange(-4, 5)
_G = np.exp(-_x ** 2 / 2) / np.exp(-_x ** 2 / 2).sum()


def pdf(values, n, circular=False):
    h = np.bincount(np.clip(values, 0, n - 1), minlength=n).astype(float)
    if circular:                                            # 音級是環狀的
        h = sum(w * np.roll(h, k) for k, w in zip(_x, _G))
    else:
        h = np.convolve(h, _G, "same")
    return h / h.sum()


def features(seq):
    """一小節 (16, 4) -> {(聲部, 特徵): 整數值}。長度只看小節內；和聲沒有音長。"""
    out = {}
    for k in (MEL, BASS):
        on = np.flatnonzero(seq[:, k] < HOLD)
        dur = []
        for t in on:
            e = t + 1
            while e < len(seq) and seq[e, k] == HOLD:
                e += 1
            dur.append(e - t - 1)
        out[k, "D_P"], out[k, "D_D"], out[k, "IOI"] = seq[on, k] % 12, np.array(dur, int), np.diff(on) - 1
    on = np.flatnonzero(seq[:, HARM])
    out[HARM, "D_P"] = np.array([c for t in on for c in range(12) if seq[t, HARM] >> c & 1], int)
    out[HARM, "IOI"] = np.diff(on) - 1
    return out


def popmag(gen, ref):
    acc = {"D_P": [], "D_D": [], "IOI": []}
    for b in range(0, len(gen), BAR):
        x, y = features(gen[b:b + BAR]), features(ref[b:b + BAR])
        for key in x:
            if len(y[key]):                                 # 原曲這小節有值才比；生成的是空的就算 0
                n = 12 if key[1] == "D_P" else 32
                c = key[1] == "D_P"
                acc[key[1]].append(np.minimum(pdf(x[key], n, c), pdf(y[key], n, c)).sum() if len(x[key]) else 0.0)
    return {k: np.mean(v) if v else np.nan for k, v in acc.items()}


def pooled(gens, refs):
    """整組合併的分布重疊（不分歌、不分小節）：只說明整體像不像，比 PopMAG 寬鬆很多。"""
    out = {}
    fg, fr = [[features(q[b:b + BAR]) for q in s for b in range(0, len(q), BAR)] for s in (gens, refs)]
    for m in ("D_P", "D_D", "IOI"):
        v = []
        for key in [k for k in fr[0] if k[1] == m]:
            a, b = (np.concatenate([f[key] for f in s]).astype(int) for s in (fg, fr))
            n = 12 if m == "D_P" else 32
            v.append(np.minimum(np.bincount(a, minlength=n) / len(a), np.bincount(b, minlength=n) / len(b)).sum())
        out[m + "_pool"] = float(np.mean(v))
    return out


def table(gens, refs):
    rows = []
    for g, r in zip(gens, refs):
        m, q = g[:, MEL], r[:, MEL]
        rows.append({"CP": cp(m, q), "GS": gs_adjacent(m), "GS_ref": gs_ref(m, q), "PCHE": abs(entropy(m) - entropy(q)), "F1": f1(m, q),
                     **popmag(g, r)})
    return {k: [float(np.nanmean([x[k] for x in rows])), float(np.nanstd([x[k] for x in rows]))] for k in rows[0]} | \
        {k: [v, 0.0] for k, v in pooled(gens, refs).items()}


def show(title, t):
    keys = list(next(iter(t.values())))
    print(f"\n{title}\n{'':22s}" + "".join(f"{k:>10s}" for k in keys))
    for n, r in t.items():
        print(f"{n:22s}" + "".join(f"{r[k][0]:10.3f}" for k in keys), flush=True)


def selftest():
    a = np.full((64, 4), [HOLD, REST, 0, 8])
    a[::4, MEL] = [60, 62, 64, 65] * 4
    a[::8, BASS] = 40
    a[::4, HARM] = 0b10010001
    t = table([a], [a])
    assert all(abs(t[k][0] - 1) < 1e-9 for k in ("CP", "GS", "GS_ref", "F1", "D_P", "D_D", "IOI", "D_P_pool")) and t["PCHE"][0] == 0


# ---------------------------------------------------------------- 主流程

def run(a):
    import torch
    sys.path[:0] = [str(ROOT), str(HERE)]
    import evaluate_v5 as E
    from src.generate_v5a3 import infill, parts_of, write_midi
    selftest()
    res, midi = {}, {}
    models = {"v5a2": E.load_model(a.v5a2, E.DEV), "v5a3": E.load_model(a.v5a3, E.DEV)}
    bank = E.ErrorBank(E.load_records("TRAIN"))
    SET = {"context": (False, False, 1.0, 1.0, "free:0"), "chord": (False, True, 1.0, 1.0, "free:0"),
           "chord+hum": (True, True, 1.0, 1.0, "free:0"), "chord+perfect": (True, True, 0.0, 0.0, "aligned")}
    for m in (4, 2):
        t, L = {}, m * BAR
        for n, (model, ck) in models.items():
            for tag, (hum, chord, sigma, bp, cond) in SET.items():
                ds = E.POP909FreeHum("val", dataset="pop909_cl", chord_path=ck.get("chord_path", "bar"), cond=cond, K=model.hum_k,
                                     mask_bars=(m,), sigma=sigma, theta=ck["theta"], bank=bank, bank_p=bp,
                                     weights=tuple(ck["weights"]), limit=a.limit)
                g, G, R = torch.Generator(E.DEV).manual_seed(0), [], []
                for b in torch.utils.data.DataLoader(ds, 64):
                    b = {k: v.to(E.DEV) for k, v in b.items()}
                    G.append(infill(model, b, chord, hum, 0.2, g, 10)[b["mask"]].view(-1, L, 4).cpu().numpy())
                    R.append(b["target"][b["mask"]].view(-1, L, 4).cpu().numpy())
                G, R = np.concatenate(G), np.concatenate(R)
                t[f"{n} {tag}"] = table(G, R)
        songs = np.array(ds.songs_of())
        rng = np.random.default_rng(0)
        other = np.array([rng.choice(np.flatnonzero(songs != s)) for s in songs])
        t["另一首歌的片段"] = table(R[other], R)
        t["原曲"] = table(R, R)
        res[f"restore_{m}"] = {"n": len(R), "table": t}
        show(f"補 {m} 小節，POP909-CL val，{len(R)} 段", t)
    # ---- FMD 用的 MIDI：A×B 的 16 小節視窗與遮罩段；參考組 = POP909-CL 訓練集的真實歌曲
    z = np.load(a.axb)
    sets = {k: z[k] for k in z.files if k not in ("names", "songs", "mask")}
    tr = E.POP909FreeHum("train", dataset="pop909_cl", cond="aligned", sigma=0.0)
    pick = np.random.default_rng(0).choice(len(tr.items), 2500, replace=False)
    ref = [tr.items[i][2]["tokens"][tr.items[i][3]:tr.items[i][3] + 16].reshape(-1, 4) for i in pick]
    cuts = [np.flatnonzero(k)[[0, -1]] + (0, 1) for k in z["mask"]]
    lens = np.random.default_rng(1).choice([hi - lo for lo, hi in cuts], len(ref))
    starts = [int(np.random.default_rng((2, i)).integers(1, 16 - n // BAR)) * BAR for i, n in enumerate(lens)]
    for scope in ("full", "gap"):
        groups = {"_ref": [r if scope == "full" else r[s:s + n] for r, s, n in zip(ref, starts, lens)]}
        groups |= {k: [q if scope == "full" else q[lo:hi] for q, (lo, hi) in zip(v, cuts)] for k, v in sets.items()}
        for k, v in groups.items():
            d = a.out / "midi" / scope / k
            d.mkdir(parents=True, exist_ok=True)
            for i, q in enumerate(v):
                write_midi(d / f"{i:05d}.mid", parts_of(q), 100)
    (a.out / "restore.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


def fmd(out):
    from frechet_music_distance import FrechetMusicDistance
    from frechet_music_distance.gaussian_estimators.utils import get_estimator_by_name
    m, res = FrechetMusicDistance("clamp2", "shrinkage", verbose=False), {}
    est = get_estimator_by_name("shrinkage")
    for scope in ("full", "gap"):
        X = {}
        for d in sorted((out / "midi" / scope).iterdir()):
            f = m._feature_extractor
            X[d.name] = np.stack([np.asarray(f.extract_feature(p)).reshape(-1) for p in sorted(d.glob("*.mid"))])
        mu, S = est.estimate_parameters(X["_ref"])
        unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
        o = unit(X["original"])
        res[scope] = {}
        for k, x in X.items():
            if k == "_ref":
                continue
            a, b = est.estimate_parameters(x)
            res[scope][k] = {"FMD": float(m._compute_fmd(mu, a, S, b)), "ACS": float((unit(x) * o).sum(1).mean()), "n": len(x)}
            print(f"{scope:5s}{k:14s} FMD {res[scope][k]['FMD']:8.2f}   CLaMP2 相似度（對 A 原段） {res[scope][k]['ACS']:.3f}", flush=True)
        np.savez_compressed(out / f"clamp2_{scope}.npz", **X)
    (out / "fmd.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--v5a2", type=Path)
    p.add_argument("--v5a3", type=Path)
    p.add_argument("--axb", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--fmd", type=Path, help="只算 FMD／ACS：給 --out 用過的資料夾")
    a = p.parse_args()
    fmd(a.fmd) if a.fmd else run(a)
