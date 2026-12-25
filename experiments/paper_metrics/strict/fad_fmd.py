"""嚴格同場比較的 FAD 與 FMD。所有系統用同一種寫法：旋律單軌、鋼琴音色、固定力度 80、100 BPM，只有音符不同。
範圍  gap = 只有補出的 4 小節（FAD 主表）；full = 前後文 + 補出段共 16 小節（FMD 主表：這樣才看得出接不接得上）
參考  truth = 測試段落自己的原曲（主表；檢定用這個）：不是任何模型的訓練資料，而且原曲 = 0 分，容易看
      train = 訓練集歌曲 2,500 段真實旋律（檢查名次會不會因參考組而變）：這些是 v5a2、v5a3 和微調版學過的歌，對沒學過的外部模型不公平
FAD   VGGish，不做 PCA；FluidR3 GM 鋼琴以 timidity 合成，響度一致。單音旋律 = 每個音的聲音相加，所以每種（音高, 長度）只合成一次再疊加（check 會和整段合成比對）
FMD   CLaMP 2 特徵 + shrinkage 估計（FMD 官方套件的模型與設定），整批前進（check 會和官方逐首計算比對）

    python common.py                                          先產生 data.npz
    ~/miniconda3/envs/musegen/bin/python fad_fmd.py fad       -> fad.json      （加 --check 只做比對；已算過的系統會跳過）
    ~/.venvs/fmd/bin/python fad_fmd.py fmd                    -> fmd.json
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import mido
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("STRICT_OUT", HERE.parents[2] / "runs" / "strict_compare"))
SF2, SR, HOLD, REST, LO, HI = "/usr/share/sounds/sf2/FluidR3_GM.sf2", 48000, 128, 129, 96, 160
STEP = 0.15                                                                # 100 BPM 的一格 16 分音符（秒）
BLOCKS = {"只給旋律": (("v5a2_mel", "v5a3_mel"), ("rwkv_ctx", "amt_medium", "ca2", "amt_ft", "ca2_ft", "copy_prev4")),      # 和 common.py 相同
          "旋律＋伴奏": (("v5a2_ctx", "v5a3_ctx"), ("ca2_acc", "ca2_acc_ft", "copy_prev4"))}


def notes(col):
    out, cur = [], None
    for t, v in enumerate([*col, REST]):
        if v == HOLD:
            continue
        if cur is not None:
            out.append((cur[0], t - cur[0], cur[1]))
        cur = (t, int(v)) if v < HOLD else None
    return out


def midi(ns):
    m = mido.MidiFile(ticks_per_beat=480)
    t = m.add_track("MELODY")
    t.append(mido.MetaMessage("set_tempo", tempo=600000))
    now = 0
    for when, v, p in sorted([((a + d) * 120, 0, p) for a, d, p in ns] + [(a * 120, 80, p) for a, d, p in ns]):
        t.append(mido.Message("note_on", note=p, velocity=v, time=when - now))
        now = when
    return m


def gauss(e, shrink=0.0):
    """平均與協方差（在 GPU 上）。FAD：一般協方差；FMD：官方 shrinkage 估計（sklearn ShrunkCovariance，0.1）"""
    import torch
    e = torch.as_tensor(e, dtype=torch.float64, device="cuda")
    m, n, p = e.mean(0), len(e), e.shape[1]
    S = (e - m).T @ (e - m) / (n if shrink else n - 1)
    return m, (1 - shrink) * S + shrink * S.trace() / p * torch.eye(p, dtype=S.dtype, device=S.device) if shrink else S


def root(g):
    """參考組：先算好協方差的平方根，重抽時重複使用"""
    import torch
    w, V = torch.linalg.eigh(g[1])
    return g[0], g[1].trace(), (V * w.clamp(min=0).sqrt()) @ V.T


def frechet(ref, g):
    import torch
    (m, tr, H), (n, T) = ref, g
    return float(((m - n) ** 2).sum() + tr + T.trace() - 2 * torch.linalg.eigvalsh(H @ T @ H).clamp(min=0).sqrt().sum())


def load(scope, done=(), only=None):
    """-> songs, [(參考名, 每段音符)], [(系統_s種子, 每段音符)]。done 裡已經算過的系統跳過；only = 只算這些系統"""
    z = np.load(OUT / "data.npz")
    mel, songs = z["X"][..., 0], z["songs"]

    def full(G):
        x = mel.copy()
        x[:, LO:HI] = G
        cont = (np.cumsum(mel[:, HI:] != HOLD, 1) == 0)                    # 原曲延續到後文的音：補出版本沒有那個起音，改成休止
        x[:, HI:][cont] = REST
        return x

    cut = lambda v: [notes(x) for x in v]
    ref = z["ref"]
    if scope == "gap":
        ref = ref[:, LO:HI].copy()
        ref[np.cumsum(ref != HOLD, 1) == 0] = REST
    refs = [("train", cut(ref)), ("truth", cut(mel[:, LO:HI] if scope == "gap" else mel))]
    S = [(f"{k}_s0", z[k]) for k in ("original", "copy_prev4", "other_song", "blank")] + [(p.stem, np.load(p)) for p in sorted((OUT / "gen").glob("*_s*.npy"))]
    todo = [(k, G) for k, G in S if k not in done and (not only or k.rsplit("_s", 1)[0] in only)]
    return songs, refs, ((k, cut(G) if scope == "gap" else cut(mel if k == "original_s0" else full(G))) for k, G in todo)      # 用到才轉換，省記憶體


# ---------------------------------------------------------------- FAD

def timidity(m, tmp):
    p = Path(tmp) / "x.mid"
    m.save(p)
    (Path(tmp) / "t.cfg").write_text(f"soundfont {SF2}\n")
    r = subprocess.run(["timidity", "-c", str(Path(tmp) / "t.cfg"), str(p), "-Ow", "-s", str(SR), "--output-mono", "-o", "-", "-idqq"],
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False).stdout
    i = r.find(b"data") + 8
    x = np.frombuffer(r[i:i + (len(r) - i) // 2 * 2], "<i2").astype(np.float32) / 32768
    if not x.any():
        raise RuntimeError("合成失敗")
    return x


def bank(keys, tmp, tail=8):
    """每種（音高, 長度）合成一次：排成一長串，每個音後面留 tail 格讓尾音消失。整段一起合成，音量比例一致。"""
    import torch
    import torchaudio.functional as AF
    keys, at, ns = sorted(keys), [], []
    t = 0
    for p, d in keys:
        ns.append((t, d, p)); at.append(t)
        t += d + tail
    x = AF.resample(torch.from_numpy(timidity(midi(ns), tmp)), SR, 16000).numpy()
    x = np.pad(x, (0, max(0, int(t * STEP * 16000) + 16000 - len(x))))
    return {k: x[int(round(a * STEP * 16000)):int(round((a + k[1] + tail) * STEP * 16000))] for k, a in zip(keys, at)}


def mix(ns, B, sec):
    y = np.zeros(int(sec * 16000), np.float32)
    for a, d, p in ns:
        s = int(round(a * STEP * 16000))
        w = B[p, d][:len(y) - s]
        y[s:s + len(w)] += w
    return y / max(1e-6, np.sqrt((y ** 2).mean())) * 0.05                   # 響度一致，避免只量到音量


def fad(a):
    import torch
    import sys
    vg = torch.hub.load(str(Path.home() / ".cache/torch/hub/harritaylor_torchvggish_master"), "vggish", source="local", postprocess=False).to("cuda").eval()
    vg.preprocess = False
    from torchvggish import mel_features, vggish_input
    W = torch.tensor(mel_features.spectrogram_to_mel_matrix(64, 257, 16000, 125, 7500), dtype=torch.float32, device="cuda")
    win = torch.tensor(mel_features.periodic_hann(400), dtype=torch.float32, device="cuda")

    def logmel(y):                                                         # 和 vggish_input 相同的算法，整批在 GPU 上算
        f = y.unfold(-1, 400, 160) * win
        return torch.log(torch.fft.rfft(f, 512).abs() @ W + 0.01).unfold(1, 96, 96).transpose(-1, -2)

    @torch.no_grad()
    def embed(N, B, sec):
        E = []
        for s in range(0, len(N), 32):
            m = logmel(torch.from_numpy(np.stack([mix(n, B, sec) for n in N[s:s + 32]])).to("cuda"))
            E.append(vg(m.reshape(-1, 1, 96, 64)).reshape(len(m), m.shape[1], 128).cpu().numpy())
        return np.concatenate(E).astype(np.float64)                         # (段, 每段幾格, 128)

    db = cache("fad", a)
    with tempfile.TemporaryDirectory() as tmp:
        for scope in a.scopes:
            sec = 10 if scope == "gap" else 39
            songs, refs, S = load(scope, db.setdefault(scope, {}), a.only)
            S = list(S)                                                    # 要先知道所有用到的音
            B = bank({(p, d) for N in [r[1] for r in refs] + [s[1] for s in S] for n in N for _, d, p in n}, tmp)
            print(scope, "不同的（音高, 長度）", len(B), flush=True)
            if a.check:
                import torchaudio.functional as AF
                N = refs[1][1][:12]
                y = np.stack([mix(n, B, sec) for n in N])
                o = torch.cat([vggish_input.waveform_to_examples(v, 16000) for v in y]).detach().numpy()
                print("log-mel 和官方的最大差", np.abs(logmel(torch.from_numpy(y).cuda()).reshape(-1, 96, 64).cpu().numpy() - o[:, 0]).max())
                E, D = embed(N, B, sec), []
                for n in N:
                    x = AF.resample(torch.from_numpy(timidity(midi(n), tmp)).cuda(), SR, 16000)
                    lead = int(round(n[0][0] * STEP * 16000))              # timidity 會剪掉開頭的休止，補回來才對得上；疊加法沒有這個問題
                    x = torch.nn.functional.pad(x, (lead, sec * 16000))[:sec * 16000]
                    with torch.no_grad():
                        D.append(vg(logmel((x / x.pow(2).mean().sqrt() * 0.05)[None]).reshape(-1, 1, 96, 64)).cpu().numpy())
                D = np.stack(D)
                print("疊加 vs 整段合成：嵌入距離中位", np.median(np.linalg.norm(E - D, axis=-1)), "；不同段落之間的距離中位", np.median(np.linalg.norm(D[:-1] - D[1:], axis=-1)))
                continue
            stat = lambda e: gauss(e.reshape(-1, 128))
            Z = {k: embed(N, B, sec) for k, N in refs}
            score(db[scope], songs, {k: root(stat(e)) for k, e in Z.items()}, ((k, embed(N, B, sec)) for k, N in S), stat, a.boot, Z["truth"], lambda: save("fad", db))


# ---------------------------------------------------------------- FMD

def fmd(a):
    import torch
    from frechet_music_distance import FrechetMusicDistance
    from frechet_music_distance.dataset_loaders import MIDIasMTFLoader
    M = FrechetMusicDistance("clamp2", "shrinkage", verbose=False)
    X, L = M._feature_extractor, MIDIasMTFLoader(verbose=False)
    X._model.text_model = torch.nn.Identity()                              # 用不到文字模型，省顯存（不能搬去 CPU：官方程式會因此把整個模型當成在 CPU 上）

    def mtf(ns):                                                           # 和 MIDIasMTFLoader.load_file 相同，只是不經過檔案
        m = midi(ns)
        return "\n".join([f"ticks_per_beat {m.ticks_per_beat}"] + [L._msg_to_str(x) for x in m.merged_track if not (x.is_meta and x.type == "track_name")])

    @torch.no_grad()
    def embed(N):
        P = [X._patchilizer.encode(mtf(n), add_special_patches=True) for n in N]
        assert max(map(len, P)) <= 512
        E, order = np.empty((len(P), 768)), np.argsort([len(p) for p in P])
        for s in range(0, len(P), 128):
            ix = order[s:s + 128]
            n = max(len(P[i]) for i in ix)
            x = torch.tensor([P[i] + [[0] * 64] * (n - len(P[i])) for i in ix])
            k = torch.tensor([[1.0] * len(P[i]) + [0.0] * (n - len(P[i])) for i in ix])
            E[ix] = X._model.get_music_features(music_inputs=x.to(X._device), music_masks=k.to(X._device)).cpu().numpy()
        return E

    stat, db = lambda e: gauss(e, 0.1), cache("fmd", a)
    for scope in a.scopes:
        songs, refs, S = load(scope, db.setdefault(scope, {}), a.only)
        if a.check:
            N, d = refs[1][1][:24], []
            with tempfile.TemporaryDirectory() as tmp:
                for i, n in enumerate(N):
                    midi(n).save(Path(tmp) / f"{i}.mid")
                    d.append(X.extract_feature(Path(tmp) / f"{i}.mid")[0])
            E = embed(N)
            print(scope, "整批 vs 官方逐首：特徵最大差", np.abs(E - np.stack(d)).max(), "；特徵大小", np.abs(E).mean())
            A = embed(refs[0][1][:600]), embed(refs[1][1][:600])
            p, q = [tuple(v.copy() for v in M._gaussian_estimator.estimate_parameters(v)) for v in A]
            t = time.time()
            print(scope, "FMD：這裡", frechet(root(stat(A[0])), stat(A[1])), "官方", M._compute_fmd(p[0], q[0], p[1], q[1]))
            h = root(stat(A[0]))
            t = time.time(); [frechet(h, stat(A[1])) for _ in range(10)]
            print("每次重抽", (time.time() - t) / 10, "秒")
            continue
        Z = {k: embed(N) for k, N in refs}
        score(db[scope], songs, {k: root(stat(e)) for k, e in Z.items()}, ((k, embed(N)) for k, N in S), stat, a.boot, Z["truth"], lambda: save("fmd", db))


def cache(kind, a):
    """已算過的結果：{範圍: {系統_s種子: {"train":…, "truth":…, "boot": […], "mtime":…}}}。生成檔更新過就重算"""
    p = OUT / f"{kind}.json"
    db = json.loads(p.read_text()) if p.exists() and not a.check else {}
    for v in db.values():
        for k in [k for k, x in v.items() if x["mtime"] != mtime(k)]:
            del v[k]
    return db


def mtime(k):
    p = OUT / "gen" / f"{k}.npy"
    return p.stat().st_mtime if p.exists() else 0


def save(kind, db):
    t = OUT / f"{kind}.json.tmp"
    t.write_text(json.dumps(db))
    t.replace(OUT / f"{kind}.json")                                        # 整份換掉，不會留下寫到一半的檔


def score(db, songs, R, S, stat, boot, truth, flush):
    """每個系統、每個種子到兩個參考組的距離；BLOCKS 裡的系統另外以歌為單位重抽（所有系統用同一組重抽，才能成對比較）。
    truth = 原曲的嵌入：重抽時系統和它自己的原曲一起抽同一批歌，再算兩者的距離"""
    rows, rng = [np.flatnonzero(songs == u) for u in np.unique(songs)], np.random.default_rng(0)
    picks = [np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))]) for _ in range(boot)]
    T = [root(stat(truth[i])) for i in picks]
    for k, e in S:
        db[k] = {r: frechet(v, stat(e)) for r, v in R.items()} | {"mtime": mtime(k)}
        if any(k.rsplit("_s", 1)[0] in o + x for o, x in BLOCKS.values()):
            db[k]["boot"] = [frechet(t, stat(e[i])) for t, i in zip(T, picks)]
        flush()                                                            # 每算完一個就存檔，中斷後可接著跑
        print(k, {r: round(db[k][r], 4) for r in R}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("fad", "fmd"))
    p.add_argument("--scopes", nargs="+", default=["gap", "full"])
    p.add_argument("--boot", type=int, default=200)
    p.add_argument("--check", action="store_true")
    p.add_argument("--only", nargs="+", help="只算這些系統（不給 = 全部）")
    a = p.parse_args()
    {"fad": fad, "fmd": fmd}[a.cmd](a)
