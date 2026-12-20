"""【V5A2】不重新訓練的兩個診斷（A1 混合 baseline、A2 推論設定），驗證集專用。

A1  節奏（起音、HOLD、休止）和伴奏用模型生成的，旋律音高換成哼唱的音（已自動對調）：
        混合·位置   每顆音取自己時間範圍內最常見的哼唱音高；範圍內無聲就用最近的有聲小段
        混合·順序   模型的音和哼唱的音由前往後配對（動態規劃）；參數沿用節奏量化的手設值，沒有調過
    如果混合法贏過模型，表示「音高照抄」沒有學到應有的程度。

A2  temperature（T）、照抄閘門偏移（b；越負越常照抄，-30 = 一律照抄）、哼唱引導強度（s；1 = 不用）：
        log p ∝ log p(無哼唱) + s·[log p(有哼唱) − log p(無哼唱)]
    s 前面加 p（例 p2）＝只引導旋律起音的音高，節奏和其他聲部不動
    在一半的歌（dev）上選設定，在另一半（check）上和預設值比較，避免挑出來的數字偏高。
    選法（先寫死）：pitch、onF 都不比預設低超過 0.01 的設定中，contour 最低的。

    python src/eval_probe_v5a2.py runs/<F4> --max-stretch 1.25 --out runs/eval_v5a2/A12_F4_val

輸出 result.json、sweep.png、compare.png、windows_*.npz。
"""
import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_data_v5a2 import ErrorBank, load_records  # noqa: E402
from dataloader.hum_draft_v5a2 import paste_tokens, quantize_tokens  # noqa: E402
from dataloader.POPloader_v5a2 import DATA_ROOT, HOLD, MEL, REST, POP909FreeHum  # noqa: E402
from Models.hum_chord_transformer_v5a2 import load_model  # noqa: E402
from src.eval_v5a2 import DP, K_DP, RULE, ci, hum_sequence, score  # noqa: E402
from src.generate_v5a2 import infill, setup_plt  # noqa: E402
from src.validate import diff_ci, mean  # noqa: E402

KEYS = ("pitch", "rel", "onF", "onF1", "contour", "contourH", "jump", "chord", "count")
SHOW = ("pitch", "onF", "contour", "contourH")
DEFAULT = (0.8, 0.0, "1")


# ---------------------------------------------------------------- A1

def note_spans(col):
    """旋律 token -> [(起點, 結束)]"""
    on = np.flatnonzero(col < HOLD)
    out = []
    for i, t in enumerate(on):
        e = t + 1
        while e < len(col) and col[e] == HOLD:
            e += 1
        out.append((t, e))
    return out


def hum_notes(draft, onset):
    """(J,) -> (音高, 起始小段)，連續同音且沒有起音標記的算同一顆。"""
    d = np.asarray(draft)
    at = np.flatnonzero((d >= 0) & (np.asarray(onset) | (np.r_[-1, d[:-1]] != d)))
    return d[at], at


def by_position(col, draft, onset, K):
    out, voiced = col.copy(), np.flatnonzero(draft >= 0)
    if len(voiced):
        for t, e in note_spans(col):
            seg = draft[t * K:e * K]
            seg = seg[seg >= 0]
            out[t] = np.bincount(seg).argmax() if len(seg) else draft[voiced[np.abs(voiced - t * K).argmin()]]
    return out


def by_order(col, draft, onset, K, sd=1.5):
    """每顆模型的音配一顆哼唱的音，順序不倒退；代價 = 時間差² / 2sd² ＋ 每多跳過一顆 1 ＋ 重複用同一顆 1。"""
    spans, (pitch, at) = note_spans(col), hum_notes(draft, onset)
    out = col.copy()
    if not spans or not len(pitch):
        return out
    t, u, N = np.array([s[0] for s in spans], float), at / K, len(pitch)
    step = np.arange(N)[:, None] - np.arange(N)[None]                  # 這顆 − 前一顆
    trans = np.where(step < 0, np.inf, np.abs(step - 1.0))
    cost, back = (t[0] - u) ** 2 / (2 * sd ** 2) + np.arange(N), []
    for x in t[1:]:
        tot = trans + cost[None]
        back.append(tot.argmin(1))
        cost = tot.min(1) + (x - u) ** 2 / (2 * sd ** 2)
    j = int((cost + np.arange(N)[::-1]).argmin())
    path = [j]
    for b in reversed(back):
        path.append(j := int(b[j]))
    out[[s[0] for s in spans]] = pitch[path[::-1]]
    return out


# ---------------------------------------------------------------- A2

class Guided:
    """包住模型：加閘門偏移與哼唱引導；infill 看到的介面不變。"""

    def __init__(self, model, scale):
        self.m, self.s, self.pitch_only = model, float(scale.lstrip("p")), scale.startswith("p")

    def eval(self):
        return self

    def __call__(self, x, mask, chord, hum, draft, chord_on, hum_on, select=None):
        on = self.m(x, mask, chord, hum, draft, chord_on, hum_on, select=select)
        if self.s == 1:
            return on
        off = self.m(x, mask, chord, hum, draft, chord_on, torch.zeros_like(hum_on), select=select)
        out = []
        for a, b in zip(on, off):
            a, b = a.float().log_softmax(-1), b.float().log_softmax(-1)
            if not self.pitch_only:
                out.append(b + self.s * (a - b))
            elif len(out) == MEL:
                mass = a[:, :HOLD].logsumexp(-1, keepdim=True)
                g = (b + self.s * (a - b))[:, :HOLD]
                out.append(torch.cat([mass + g.log_softmax(-1), a[:, HOLD:]], -1))
            else:
                out.append(a)
        return out


def generate(model, loader, device, setting, seed, rounds):
    T, bias, scale = setting
    gen, out = torch.Generator(device).manual_seed(seed), []
    old = model.copy.gate.bias.data.clone()
    model.copy.gate.bias.data += bias
    try:
        for batch in loader:
            b = {k: v.to(device) for k, v in batch.items()}
            out += list(infill(Guided(model, scale), b, True, True, T, gen, rounds).cpu().numpy())
    finally:
        model.copy.gate.bias.data.copy_(old)
    return out


# ---------------------------------------------------------------- 主流程

def score_all(gens, data, hseq):
    rows = {k: [] for k in KEYS}
    for g, s, h in zip(gens, data, hseq):
        r = score(g, s["target"] if g.ndim == 2 else s["target"][:, MEL], s["mask"], s["chord"], h)
        col = g[:, MEL] if g.ndim == 2 else g
        r["count"] = ((col[s["mask"]] < HOLD).sum(), (s["target"][:, MEL][s["mask"]] < HOLD).sum())
        for k in KEYS:
            rows[k].append(r[k])
    return {k: np.array(v, float) for k, v in rows.items()}


def swap_pitch(gens, data, K, fn):
    out = []
    for g, s in zip(gens, data):
        g, mk = g.copy(), s["mask"]
        J = int(mk.sum()) * K
        g[mk, MEL] = fn(g[mk, MEL], s["draft"][:J], s["hum"][:J, 2] > 0, K)
        out.append(g)
    return out


def name_of(s):
    return f"T{s[0]:g} b{s[1]:g} s{s[2]}"


def line(n, r):
    return f"{n:22s}" + "".join(f"{mean(r[k]):10.3f}" for k in KEYS)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--conds", nargs="+", default=["aligned", "free:0", "free:0.5", "free:1"])
    p.add_argument("--sweep-cond", default="free:0.5")
    p.add_argument("--temps", type=float, nargs="+", default=[0.8, 0.5, 0.2])
    p.add_argument("--biases", type=float, nargs="+", default=[0.0, -2.0, -30.0])
    p.add_argument("--scales", nargs="+", default=["1", "1.5", "2", "p2", "p4"])
    p.add_argument("--mask-bars", type=int, nargs="+", default=[2, 4])
    p.add_argument("--max-stretch", type=float, default=0.0)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "eval_v5a2" / "probe_val")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(a.checkpoint, device)
    if model.copy is None:
        sys.exit("這個診斷需要有「音高照抄」的模型（F4、full）")
    a.out.mkdir(parents=True, exist_ok=True)
    K, bank = model.hum_k, ErrorBank(load_records("TRAIN"))

    def dataset(cond, K):
        return POP909FreeHum("val", root=a.data_root, mask_bars=a.mask_bars, theta=ck["theta"], sigma=1.0, bank=bank,
                             bank_p=1.0, K=K, cond=cond, max_stretch=a.max_stretch, limit=a.limit, seed=0)

    def load(cond, keep=None):
        out = {}
        for k in sorted({1, K, K_DP}):
            ds = dataset(cond, k)
            idx = [i for i, s in enumerate(ds.songs_of()) if keep is None or s in keep]
            out[k] = ([{q: v.numpy() for q, v in ds[i].items()} for i in idx],
                      torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), a.batch_size))
            songs = [ds.songs_of()[i] for i in idx]
        hseq = [hum_sequence(s["hum"][:int(s["mask"].sum()) * K_DP]) for s in out[K_DP][0]]
        return out, songs, hseq

    ids = sorted(set(dataset("aligned", 1).songs_of()))
    ids = [ids[i] for i in np.random.default_rng(0).permutation(len(ids))]
    dev, check = set(ids[:len(ids) // 2]), set(ids[len(ids) // 2:])
    report = {"args": {k: str(v) for k, v in vars(a).items()}, "dev": sorted(dev), "check": sorted(check)}
    save = lambda: (a.out / "result.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))

    # ---- A2：dev 上掃描
    D, songs, hseq = load(a.sweep_cond, dev)
    print(f"A2 掃描（dev，{a.sweep_cond}，{len(songs)} 視窗、{len(dev)} 首）\n{'':22s}" + "".join(f"{k:>10s}" for k in KEYS))
    sweep = {}
    for st in dict.fromkeys([DEFAULT, *product(a.temps, a.biases, a.scales)]):
        r = score_all(generate(model, D[K][1], device, st, a.seed, a.rounds), D[K][0], hseq)
        sweep[st] = {k: mean(r[k]) for k in KEYS}
        print(line(name_of(st), r), flush=True)
        report["sweep"] = {name_of(s): v for s, v in sweep.items()}
        save()
    d0 = sweep[DEFAULT]
    ok = [s for s, v in sweep.items() if v["pitch"] >= d0["pitch"] - 0.01 and v["onF"] >= d0["onF"] - 0.01]
    best = min(ok, key=lambda s: sweep[s]["contour"])
    report["best"] = best
    print(f"選到 {name_of(best)}")

    # ---- A1 ＋ A2：全部條件。選出的設定只在 check 上和預設比
    report["conds"] = {}
    for cond in a.conds:
        D, songs, hseq = load(cond)
        base = generate(model, D[K][1], device, DEFAULT, a.seed, a.rounds)
        gens = {"F": base, "F·混合位置": swap_pitch(base, D[K][0], K, by_position),
                "F·混合順序": swap_pitch(base, D[K][0], K, by_order)}
        if best != DEFAULT:
            gens["F·新設定"] = generate(model, D[K][1], device, best, a.seed, a.rounds)
        for n, k in ((RULE, 1), (DP, K_DP)):
            gens[n] = []
            for s in D[k][0]:
                L = int(s["mask"].sum())
                h = s["hum"][:L * k]
                pitch, on = np.where(h[:, 1] > 0, h[:, 0], np.nan), h[:, 2] > 0
                mel = s["target"][:, MEL].copy()
                mel[s["mask"]] = (paste_tokens(pitch, on, int(s["k"])) if k == 1 else
                                  quantize_tokens(pitch, on, int(s["k"]), L, k))
                gens[n].append(mel)
        rows = {n: score_all(g, D[1][0], hseq) for n, g in gens.items()}
        np.savez_compressed(a.out / f"windows_{cond.replace(':', '')}.npz", songs=np.array(songs),
                            **{f"{n}|{k}": v for n, r in rows.items() for k, v in r.items()})
        sel = {"all": np.ones(len(songs), bool), "check": np.array([s in check for s in songs])}
        rep = report["conds"][cond] = {"windows": len(songs)}
        for part, m in sel.items():
            sg = [s for s, q in zip(songs, m) if q]
            rep[part] = {"table": {n: {k: {"mean": mean(v[m]), "ci95": ci(v[m], sg)} for k, v in r.items()} for n, r in rows.items()},
                         "diff": {f"{x} − {y}": {k: diff_ci(rows[x][k][m], sg, rows[y][k][m], sg) for k in SHOW}
                                  for x, y in (("F·混合位置", "F"), ("F·混合順序", "F"), ("F·新設定", "F"), ("F·新設定", "F·混合順序"),
                                               ("F·混合順序", DP), ("F·新設定", DP), ("F", DP)) if x in rows}}
            print(f"\n== {cond}（{'全部驗證集' if part == 'all' else '只有 check 的歌'}，{int(m.sum())} 視窗）\n{'':22s}"
                  + "".join(f"{k:>10s}" for k in KEYS))
            for n, r in rows.items():
                print(line(n, {k: v[m] for k, v in r.items()}))
            for n, d in rep[part]["diff"].items():
                print(f"  {n}  " + "  ".join(f"{k} {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for k, v in d.items()))
            sys.stdout.flush()
        save()

    # ---- 圖
    plt = setup_plt()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for q, key in zip(ax, ("pitch", "onF")):
        for s, v in sweep.items():
            q.scatter(v["contour"], v[key], color=plt.cm.viridis(a.scales.index(s[2]) / max(1, len(a.scales) - 1) if s[2] in a.scales else 0),
                      marker={0.8: "o", 0.5: "s", 0.2: "^"}.get(s[0], "x"), s=30 + 25 * (s[1] < 0) + 35 * (s[1] < -10))
        q.scatter(d0["contour"], d0[key], s=170, facecolors="none", edgecolors="k", label="預設")
        q.scatter(sweep[best]["contour"], sweep[best][key], s=170, facecolors="none", edgecolors="#c0392b", lw=2, label=f"選到：{name_of(best)}")
        q.set_xlabel("走向距離（越低越好）")
        q.set_ylabel({"pitch": "音高正確率", "onF": "起音 F1"}[key])
        q.legend(fontsize=8)
    fig.suptitle(f"A2 推論設定掃描（dev 的歌，{a.sweep_cond}）；圓 T=0.8、方 0.5、三角 0.2；顏色由深到淺 = s 依序 {'、'.join(a.scales)}；點越大越常照抄", fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out / "sweep.png")
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    for q, key in zip(ax, SHOW):
        for i, n in enumerate(report["conds"][a.conds[0]]["check"]["table"]):
            t = [report["conds"][c]["check"]["table"][n][key] for c in a.conds]
            y = np.array([v["mean"] for v in t])
            q.errorbar(np.arange(len(y)) + 0.05 * i, y, yerr=np.abs(np.array([v["ci95"] for v in t]).T - y), marker="o", ms=4, capsize=2,
                       ls="--" if n in (RULE, DP) else "-", label=n)
        q.set_xticks(range(len(a.conds)), a.conds)
        q.set_title({"pitch": "音高正確率 ↑", "onF": "起音 F1 ↑", "contour": "走向距離（對原旋律）↓", "contourH": "走向距離（對哼唱）↓"}[key])
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(a.out / "compare.png")
    print(f"\n結果寫在 {a.out}/")


if __name__ == "__main__":
    main()
