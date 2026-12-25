"""嚴格同場比較：所有模型共用同一組測試段落、同一套指標。只用驗證集，不訓練 v5a2／v5a3。

測試段落  POP909-CL 驗證集歌曲（v5a2、v5a3 都沒訓練過），16 小節視窗 = 前 6 + 挖空 4 + 後 6，每 4 小節滑動一次（挖空處互不重疊）。
          挖空、前文、後文三處都要有旋律。16 分音符格點，單音旋律（同一格取最高音）。
系統輸出  <out>/gen/<系統>_s<seed>.npy，形狀 (段數, 64)：挖空 4 小節的旋律 token（0–127 起音、128 延續、129 休止）

指標（H、GS、D 的公式照 Structure-Aware Infilling 公開的 statistics.py 與 utils.py）
    H    補出段音級直方圖對前後文直方圖的交叉熵，log2；兩邊次數先各加 1e-4
    GS   補出段每小節 × 前後文每小節，16 維起音向量的一致率平均
    D    補出旋律與原旋律的對齊距離；12 個移調取最小
空段（一個音都沒補）：官方 D 回傳 0，等於滿分；這裡改成「原曲每個音都沒對到」的代價。H 官方本來就會給很差的分數；GS 照官方，另列空段比例。
D 是把「補出的每個音」的代價加總，音補得越少分數越好，所以另外算 D_per = D ÷ 補出的音數。
"""
import os
import sys
from pathlib import Path

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE.parent)]
HOLD, REST, BAR = 128, 129, 16
PAST, GAP, FUT = 6, 4, 6
LO, HI, T = PAST * BAR, (PAST + GAP) * BAR, (PAST + GAP + FUT) * BAR
OUT = Path(os.environ.get("STRICT_OUT", ROOT / "runs" / "strict_compare"))


# ---------------------------------------------------------------- 測試段落

def _songs(split):
    from dataloader.POPloader_v5a3 import load_all, split_parts
    songs = load_all(dataset="pop909_cl")
    return songs, split_parts(songs, 0, "pop909_cl")[split]


def windows(split="val", hop=4):
    """-> [(歌, 段落 index, 段落, 起始小節)]"""
    songs, ids = _songs(split)
    out = []
    for sid in ids:
        for j, seg in enumerate(songs[sid]):
            on = (seg["tokens"][..., 0] < HOLD).any(1)
            for b in range(0, len(on) - PAST - GAP - FUT + 1, hop):
                if on[b:b + PAST].any() and on[b + PAST:b + PAST + GAP].any() and on[b + PAST + GAP:b + PAST + GAP + FUT].any():
                    out.append((sid, j, seg, b))
    return out


def testset():
    """-> (W, X (N, 256, 4) 完整答案, songs)"""
    W = windows("val")
    X = np.stack([s["tokens"][b:b + PAST + GAP + FUT].reshape(-1, 4) for _, _, s, b in W]).astype(np.int64)
    return W, X, np.array([w[0] for w in W])


def train_windows(dev=0.05):
    """外部模型微調用：和 v5a3 相同的訓練歌曲，切成同規格的 16 小節。另留 5% 的訓練歌曲決定何時停，完全不碰測試歌曲。-> (訓練, 開發)，各為 (N, 256, 4)"""
    W = windows("train")
    S = np.array([w[0] for w in W])
    M = np.stack([s["tokens"][b:b + PAST + GAP + FUT].reshape(-1, 4) for _, _, s, b in W]).astype(np.int64)
    U = np.random.default_rng(0).permutation(np.unique(S))
    d = np.isin(S, U[:round(dev * len(U))])
    return M[~d], M[d]


SHIFTS = (-5, 6)                                                           # 移調增強範圍，和 v5a2、v5a3 訓練時相同


def finetune(model, make, loss, lr, bs, epochs, micro=4, seed=0):
    """make(段落 (256, 4), rng) -> 一筆訓練資料；loss(一批資料) -> (總和, 個數)。每半個 epoch 看一次開發集，留最好的權重。
    一批分成 micro 筆一組累積梯度再更新：結果和整批一起算相同，只是省顯存。"""
    import copy
    import torch
    from dataloader.augment_v35 import shift_tokens
    tr, dv = train_windows()
    rng, n = np.random.default_rng(seed), len(tr) // bs
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 200) * max(0.05, 1 - i / (n * epochs)))
    D = sorted((make(x, np.random.default_rng(i)) for i, x in enumerate(dv)), key=lambda b: len(b[0]))
    best, keep = np.inf, None

    def check(tag):
        nonlocal best, keep
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            t = np.sum([[float(x) for x in loss(D[i:i + bs])] for i in range(0, len(D), micro)], 0)
        v = t[0] / t[1]
        if v < best:
            best, keep = v, {k: w.detach().cpu().clone() for k, w in model.state_dict().items()}
        print(f"{tag}：開發集每標記 loss {v:.4f}" + ("（目前最好）" if v == best else ""), flush=True)
        model.train()

    print(f"微調：訓練 {len(tr)} 段、開發 {len(dv)} 段，每 epoch {n} 步", flush=True)
    check("微調前")
    for e in range(epochs):
        order = rng.permutation(len(tr))
        for i in range(n):
            B = [make(shift_tokens(tr[j], int(rng.integers(SHIFTS[0], SHIFTS[1] + 1))), rng) for j in order[i * bs:(i + 1) * bs]]
            B.sort(key=lambda b: len(b[0]))                                # 長度相近的放一起，少補空白
            c = 0
            for m in range(0, bs, micro):
                with torch.autocast("cuda", torch.bfloat16):
                    s, k = loss(B[m:m + micro])
                s.backward()
                c += k
            for w in model.parameters():
                if w.grad is not None:
                    w.grad /= c
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            if i + 1 in (n // 2, n):
                check(f"epoch {e + (i + 1) / n:.1f}")
    model.load_state_dict(keep)
    return model.eval()


# ---------------------------------------------------------------- 音符 <-> 格點

def notes(col):
    """旋律 token -> [(起始格, 長度, 音高)]"""
    out, cur = [], None
    for t, v in enumerate([*col, REST]):
        if v == HOLD:
            continue
        if cur is not None:
            out.append((cur[0], t - cur[0], cur[1]))
        cur = (t, int(v)) if v < HOLD else None
    return out


def to_gap(ns, n=GAP * BAR):
    """[(起始格（可為小數）, 長度, 音高)]，時間以挖空處開頭為 0 -> (n,) token。規則和資料集相同：同一格取最高音，後音截斷前音。"""
    on = {}
    for s, d, p in ns:
        k = int(np.floor(s + 0.5))
        if 0 <= k < n and 0 <= p < HOLD and (k not in on or p > on[k][0]):
            on[k] = (int(p), max(k + 1, int(np.floor(s + d + 0.5))))
    g = np.full(n, REST, np.int64)
    for k in sorted(on):
        p, e = on[k]
        g[k:e], g[e:], g[k] = HOLD, REST, p
    return g


def save(name, seed, G):
    G = np.asarray(G, np.int64)
    assert G.shape[1:] == (GAP * BAR,), G.shape
    (OUT / "gen").mkdir(parents=True, exist_ok=True)
    np.save(OUT / "gen" / f"{name}_s{seed}.npy", G)
    on = (G < HOLD).sum(1)
    print(f"{name}_s{seed}: {len(G)} 段，每段音數平均 {on.mean():.1f}、中位 {np.median(on):.0f}，空段 {(on == 0).mean():.1%}", flush=True)


# ---------------------------------------------------------------- 指標

def _pch(p, eps=1e-4):
    h = np.bincount(p % 12, minlength=12) + eps
    return h / h.sum()


def H(gen, ctx):
    return float(-(_pch(gen[gen < HOLD]) * np.log2(_pch(ctx[ctx < HOLD]))).sum())


def GS(gen, ctx):
    a, b = (gen < HOLD).reshape(-1, BAR), (ctx < HOLD).reshape(-1, BAR)
    return float(1 - (a[:, None] != b[None]).mean())


@njit(cache=True)
def _dp(a, b):
    """官方 _melody_simularity_impl 逐格移植（含負索引）：a = 原曲、b = 生成，開頭各多一個平均音級；b 要走完，a 可以停在任何位置。"""
    n, m = len(a), len(b)
    w = np.empty((n, m))
    for i in range(n):
        for j in range(m):
            d = (a[i] - b[j]) % 12
            w[i, j] = min(d, 12 - d)
    d = np.zeros((n, m))
    for i in range(n):
        d[i, 0] = d[i - 1, 0] + w[i, 0]
    for j in range(1, m):
        d[0, j] = d[0, j - 1] + w[0, j]
    d[:, -1] = np.inf
    d[-1, :] = np.inf
    for i in range(1, n):
        for j in range(1, m):
            d[i, j] = min(d[i - 1, j - 1], d[i - 2, j - 1] + w[i - 1, j], d[i - 1, j - 2] + w[i, j - 1]) + w[i, j]
    return d[:, -1].min()


def _lead(p):
    return np.concatenate([[(p % 12).mean()], p.astype(float)])


def unmatched(ref):
    """一個音都沒對到時的代價：沿用官方公式對「沒對到的音」的計價（每個音到平均音級的距離）"""
    d = (_lead(ref)[1:] - _lead(ref)[0]) % 12
    return float(np.minimum(d, 12 - d).sum())


def D(gen, ref):
    q, c = gen[gen < HOLD], ref[ref < HOLD]
    return min(_dp(_lead(c + s), _lead(q)) for s in range(12)) if len(q) else unmatched(c)


def f1(gen, ref):
    a, b = gen < HOLD, ref < HOLD
    return float(2 * (a & (gen == ref)).sum() / max(1, a.sum() + b.sum()))


# 可以直接比的組合（輸入完全相同）：[(Ours, 其他系統)]
BLOCKS = {"只給旋律": (("v5a2_mel", "v5a3_mel"), ("rwkv_ctx", "amt_medium", "ca2", "amt_ft", "ca2_ft", "copy_prev4")),
          "旋律＋伴奏": (("v5a2_ctx", "v5a3_ctx"), ("ca2_acc", "ca2_acc_ft", "copy_prev4"))}
COLS = ("H", "GS", "D", "dH", "dGS", "D_per", "F1", "D_official", "n", "blank")


def rows(G, X):
    """G (N, 64) 補出的旋律、X (N, 256, 4) 答案 -> (N, len(COLS))。dH、dGS = 和同一段原曲的差的絕對值。"""
    out = np.empty((len(G), len(COLS)))
    for i, (g, x) in enumerate(zip(G, X)):
        mel = x[:, 0]
        r, c = mel[LO:HI], np.concatenate([mel[:LO], mel[HI:]])
        n, h, gs, d = int((g < HOLD).sum()), H(g, c), GS(g, c), D(g, r)
        out[i] = (h, gs, d, abs(h - H(r, c)), abs(gs - GS(r, c)), d / (n or (r < HOLD).sum()), f1(g, r), d if n else 0.0, n, n == 0)
    return out


def baselines(X, songs):
    """沒有模型的對照：原曲、複製前 4 小節、貼另一首歌、什麼都不補"""
    rng, ref = np.random.default_rng(0), X[:, LO:HI, 0]
    other = np.array([rng.choice(np.flatnonzero(songs != s)) for s in songs])
    prev = X[:, LO - GAP * BAR:LO, 0].copy()
    prev[:, 0] = np.where(prev[:, 0] == HOLD, REST, prev[:, 0])
    othr = ref[other].copy()
    othr[:, 0] = np.where(othr[:, 0] == HOLD, REST, othr[:, 0])
    return {"original": ref, "copy_prev4": prev, "other_song": othr, "blank": np.full_like(ref, REST)}


if __name__ == "__main__":
    W, X, songs = testset()
    print(f"{len(X)} 段、{len(set(songs))} 首；每段原曲音數中位 {np.median((X[:, LO:HI, 0] < HOLD).sum(1)):.0f}")
    # FAD、FMD 的參考組：訓練集歌曲的同規格片段（和測試段落不同歌）
    T_ = windows("train")
    pick = np.random.default_rng(0).choice(len(T_), min(2500, len(T_)), replace=False)
    ref = np.stack([T_[i][2]["tokens"][T_[i][3]:T_[i][3] + PAST + GAP + FUT, :, 0].reshape(-1) for i in pick]).astype(np.int64)
    assert not {T_[i][0] for i in pick} & set(songs), "參考組和測試歌曲重疊"
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "data.npz", X=X, songs=songs, ref=ref, ref_songs=np.array([T_[i][0] for i in pick]), **baselines(X, songs))
    print(f"參考組：訓練集 {len(T_)} 段中取 {len(ref)} 段、{len({T_[i][0] for i in pick})} 首")
    assert all((to_gap(notes(v[LO:HI])) == np.where(np.cumsum(v[LO:HI] != HOLD) == 0, REST, v[LO:HI])).all() for v in X[..., 0]), "格點來回轉換"
    print(f"{'':12s}" + "".join(f"{c:>13s}" for c in COLS))
    for k, G in baselines(X, songs).items():
        r = rows(G, X)
        print(f"{k:12s}" + "".join(f"{a:7.3f}±{b:5.2f}" for a, b in zip(r.mean(0), r.std(0))), flush=True)
