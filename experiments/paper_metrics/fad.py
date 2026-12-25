"""FAD（VGGish，不做 PCA 後處理）與補回原段任務的 FMD。只用驗證集，不訓練。

FAD：MIDI 用同一音色（FluidR3 GM 鋼琴，timidity，48 kHz 單聲道）合成後，比較嵌入的高斯分布距離；參考組與 FMD 相同（POP909-CL 訓練集真實片段）。
    python fad.py gen --v5a2 … --v5a3 … --out runs/sota_compare       補回原段（只給前後文）寫成 MIDI：midi_restore/{full,gap}/…
    python fad.py fad --out runs/sota_compare                          -> fad.json
    ~/.venvs/fmd/bin/python fad.py fmd --out runs/sota_compare         -> fmd_restore.json
"""
import argparse
import io
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
SF2, SR = "/usr/share/sounds/sf2/FluidR3_GM.sf2", 48000
AXB = ("original", "paste_song", "rule", "v5a2_hum", "v5a3_hum")
RES = ("original", "other_song", "v5a2", "v5a3")
PAIRS = {"axb": (("v5a3_hum", "v5a2_hum"), ("v5a2_hum", "rule"), ("v5a3_hum", "rule"), ("v5a2_hum", "original"), ("v5a3_hum", "original")),
         "restore": (("v5a3", "v5a2"), ("v5a2", "original"), ("v5a3", "original"), ("v5a2", "other_song"))}


def gen(a):
    import torch
    import evaluate_v5 as E
    from src.generate_v5a3 import infill, parts_of, write_midi
    sets = {}
    for n, p in (("v5a2", a.v5a2), ("v5a3", a.v5a3)):
        model, ck = E.load_model(p, E.DEV)
        ds = E.POP909FreeHum("val", dataset="pop909_cl", chord_path=ck.get("chord_path", "bar"), cond="free:0", K=model.hum_k,
                             mask_bars=(4,), sigma=1.0, theta=ck["theta"], weights=tuple(ck["weights"]), limit=a.limit)
        g, G, R, M = torch.Generator(E.DEV).manual_seed(0), [], [], []
        for b in torch.utils.data.DataLoader(ds, 32):
            b = {k: v.to(E.DEV) for k, v in b.items()}
            q, k = b["target"].clone(), b["mask"]
            q[k] = infill(model, b, False, False, 0.2, g, 10)[k]
            G.append(q.cpu().numpy()); R.append(b["target"].cpu().numpy()); M.append(k.cpu().numpy())
        sets[n], R, M = np.concatenate(G), np.concatenate(R), np.concatenate(M)
    songs, rng = np.array(ds.songs_of()), np.random.default_rng(0)
    X = R.copy()
    for i, s in enumerate(songs):
        j = rng.choice(np.flatnonzero(songs != s)); X[i][M[i]] = R[j][M[j]]
    sets |= {"original": R, "other_song": X}
    for k, v in sets.items():
        for scope in ("full", "gap"):
            d = a.out / "midi_restore" / scope / k
            d.mkdir(parents=True, exist_ok=True)
            for i, q in enumerate(v):
                write_midi(d / f"{i:05d}.mid", parts_of(q if scope == "full" else q[M[i]]), 100)
    (a.out / "midi_restore" / "songs.json").write_text(json.dumps(songs.tolist()))


def groups(a, scope):
    m = a.out / "midi" / scope
    yield "ref", "_ref", m / "_ref"
    for k in AXB:
        yield "axb", k, m / k
    for k in RES:
        yield "restore", k, a.out / "midi_restore" / scope / k


def songs(a):
    n = np.load(a.out.parent / "paper_metrics_v5_cl" / "gen_pop909_cl_free0.npz")["names"]
    return {"axb": np.array([x.split("_")[1] for x in n]), "restore": np.array(json.loads((a.out / "midi_restore" / "songs.json").read_text()))}


def frechet(x, y):
    (m, S), (n, T) = [(v.mean(0), np.cov(v, rowvar=False)) for v in (x, y)]
    w, V = np.linalg.eigh(S)
    H = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    return float(((m - n) ** 2).sum() + np.trace(S) + np.trace(T) - 2 * np.sqrt(np.clip(np.linalg.eigvalsh(H @ T @ H), 0, None)).sum())


def wav(p):
    import soundfile as sf
    r = subprocess.run(["timidity", "-c", CFG, str(p), "-Ow", "-s", str(SR), "--output-mono", "-o", "-", "-idqq"],
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False).stdout
    r = bytearray(r)                                              # 串流輸出的 WAV 標頭長度不可靠：直接讀 16 位元資料
    i = r.find(b"data") + 8
    x = np.frombuffer(bytes(r[i:i + (len(r) - i) // 2 * 2]), "<i2").astype(np.float32) / 32768
    if len(x) < SR or not x.any():
        raise RuntimeError(f"合成失敗：{p}")
    return x / max(1e-6, np.sqrt((x ** 2).mean())) * 0.05          # 響度一致，避免 FAD 只量到音量


def fad(a):
    import torch
    import torchaudio.functional as AF
    global CFG
    CFG = str(Path(tempfile.mkdtemp()) / "t.cfg")                  # 只用這個音色庫，不讀系統預設
    Path(CFG).write_text(f"soundfont {SF2}\n")
    dev = "cuda"
    vg = torch.hub.load(str(Path.home() / ".cache/torch/hub/harritaylor_torchvggish_master"), "vggish", source="local", postprocess=False).to(dev).eval()
    vg.preprocess, vg.device = True, dev
    emb = {}
    with ThreadPoolExecutor(7) as ex, torch.no_grad():
        for scope in ("gap", "full"):
            for t, k, d in groups(a, scope):
                fs = sorted(d.glob("*.mid"))[:a.limit]
                V, iv = [], []
                for s in range(0, len(fs), 56):
                    for i, x in enumerate(ex.map(wav, fs[s:s + 56]), s):
                        x = x[:SR * (39 if scope == "full" else 10)]
                        y = AF.resample(torch.from_numpy(x).to(dev), SR, 16000).cpu().numpy()
                        e = vg(y, 16000).detach().cpu().numpy().reshape(-1, 128)
                        V.append(e); iv += [i] * len(e)
                emb[scope, t, k] = {"vggish": (np.concatenate(V), np.array(iv))}
                print(scope, t, k, len(fs), emb[scope, t, k]["vggish"][0].shape, flush=True)
    res, S = {}, songs(a)
    for scope in ("full", "gap"):
        for e in ("vggish",):
            ref = emb[scope, "ref", "_ref"][e][0].astype(np.float64)
            for t in ("axb", "restore"):
                ks = AXB if t == "axb" else RES
                P = {k: frechet(ref, emb[scope, t, k][e][0]) for k in ks}
                rows = {k: [np.flatnonzero(emb[scope, t, k][e][1] == i) for i in range(len(S[t][:a.limit]))] for k in ks}
                U = np.unique(S[t][:a.limit]); rng = np.random.default_rng(0); B = {k: [] for k in ks}
                for _ in range(a.boot):
                    pick = np.concatenate([np.flatnonzero(S[t][:a.limit] == u) for u in rng.choice(U, len(U))])
                    for k in ks:
                        B[k].append(frechet(ref, emb[scope, t, k][e][0][np.concatenate([rows[k][i] for i in pick])]))
                diff = {f"{x}-{y}": [P[x] - P[y], *np.percentile(np.subtract(B[x], B[y]), [2.5, 97.5]).tolist()] for x, y in PAIRS[t]}
                res[f"{t}/{scope}/{e}"] = {"FAD": P, "diff_ci95": diff}
                print(t, scope, e, {k: round(v, 4) for k, v in P.items()}, {k: [round(z, 4) for z in v] for k, v in diff.items()}, flush=True)
    if a.limit is None:
        (a.out / "fad.json").write_text(json.dumps(res, indent=1))


def fmd(a):
    from frechet_music_distance import FrechetMusicDistance
    from frechet_music_distance.gaussian_estimators.utils import get_estimator_by_name
    m, est, res = FrechetMusicDistance("clamp2", "shrinkage", verbose=False), get_estimator_by_name("shrinkage"), {}
    s = songs(a)["restore"][:a.limit]; U = np.unique(s)
    for scope in ("full", "gap"):
        mu, S = est.estimate_parameters(np.load(a.out / f"clamp2_{scope}.npz")["_ref"])
        w, V = np.linalg.eigh(S); H = (V * np.sqrt(np.clip(w, 0, None))) @ V.T

        def f(x):
            n, T = est.estimate_parameters(x)
            return float(((mu - n) ** 2).sum() + np.trace(S) + np.trace(T) - 2 * np.sqrt(np.clip(np.linalg.eigvalsh(H @ T @ H), 0, None)).sum())
        X = {k: np.stack([np.asarray(m._feature_extractor.extract_feature(p)).reshape(-1)
                          for p in sorted((a.out / "midi_restore" / scope / k).glob("*.mid"))[:a.limit]]) for k in RES}
        P = {k: f(x) for k, x in X.items()}
        print(scope, P, flush=True)
        rng = np.random.default_rng(0)
        picks = [np.concatenate([np.flatnonzero(s == u) for u in rng.choice(U, len(U))]) for _ in range(60)]
        B = {k: [f(X[k][i]) for i in picks] for k in RES}
        res[scope] = {"FMD": P, "diff_ci95": {f"{x}-{y}": [P[x] - P[y], *np.percentile(np.subtract(B[x], B[y]), [2.5, 97.5]).tolist()] for x, y in PAIRS["restore"]}}
        print(scope, res[scope]["diff_ci95"], flush=True)
    if a.limit is None:
        (a.out / "fmd_restore.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("gen", "fad", "fmd"))
    for k in ("v5a2", "v5a3", "out"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--boot", type=int, default=200)
    a = p.parse_args()
    {"gen": gen, "fad": fad, "fmd": fmd}[a.step](a)
