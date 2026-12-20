"""【V5A1】baseline「貼上＋自動對調」：不用模型、不偷看答案，把量化後的哼唱移到前後文的調上。

草稿：哼唱特徵（相對音高）-> 扣掉整體音準偏差（環狀平均）-> 逐音四捨五入 -> 補滿 ≤ 2 格的縫
對調：選整數 k 最大化 w·f(k)，f 只用前後文、和弦與哼唱：
    pc     哼唱移 k 後的音級，在前後文旋律音級分佈（時值加權、加一平滑）下的平均 log 機率
    reg    −((哼唱平均音高 + k − 前後文平均音高) / 12)²
    seam   −(接縫前後的音程絕對值平均) / 12
    chord  落在該小節和弦內音的比例（HumTrans 沒有和弦，為 0）
權重 w 只在驗證集上搜尋（POP909 val＋TRAIN 誤差庫；HumTrans VALID），目標是絕對音高正確率。TEST 只評估。

對照：auto = 本 baseline；oracle = 同一份草稿但用標準答案選最佳 k（上限，不可實際使用）；<模型>/gen = 模型生成。
指標同 eval_paste_baseline_v5a1.py；CI 以曲目為單位 bootstrap。只比主旋律。

    python src/eval_autotranspose_v5a1.py runs/<A> runs/<B>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_data_v5a1 import (ErrorBank, exclude_songs, load_records, make_humtrans_loader,  # noqa: E402
                                      make_pop_loader, music_id)
from dataloader.POPloader_v5a1 import HOLD, MEL, QUALITIES, REST, STEPS_PER_BAR  # noqa: E402
from Models.hum_chord_transformer_v5a1 import load_model  # noqa: E402
from src.eval_paste_baseline_v5a1 import METRICS, paste, score  # noqa: E402
from src.generate_v5a1 import infill  # noqa: E402
from src.validate import diff_ci, mean  # noqa: E402
from src.validate_v5a1 import CHORD_TONES, sounding  # noqa: E402

KS = np.arange(-36, 37)
BASE = 60
FEATS = ("pc", "reg", "seam", "chord")


def draft(hum, max_gap=2):
    """hum (L, 3) = [相對音高, 有聲, 起音] -> 以 BASE 為中心的旋律 token (L,)"""
    pitch = np.where(hum[:, 1] > 0, hum[:, 0], np.nan)
    v = np.isfinite(pitch)
    if not v.any():
        return paste(pitch, hum[:, 2] > 0)
    tune = np.angle(np.exp(2j * np.pi * pitch[v]).mean()) / (2 * np.pi)
    return paste(pitch - tune + BASE, hum[:, 2] > 0, max_gap)


def shift(tok, k):
    return np.where(tok < HOLD, np.clip(tok + k, 0, 127), tok)


def features(d, mel, mask, chord):
    """(len(KS), 4)。mel 的遮罩區不會被讀取。"""
    ctx = np.where(mel > REST, REST, mel)        # 視窗尾端的填充格（MASK）當休止，否則會被算成最後一顆音的延長
    i0, i1 = np.flatnonzero(mask)[[0, -1]]
    left, right = sounding(ctx[:i0]), sounding(ctx[i1 + 1:])     # 兩側分開讀，答案不會經由 HOLD 漏進來
    c = np.concatenate([left, right])
    c = c[(c >= 0) & (c < HOLD)]
    s = sounding(d)
    t = np.flatnonzero(s >= 0)
    out = np.zeros((len(KS), len(FEATS)))
    if not len(t) or not len(c):
        return out
    n = s[t]
    logp = np.log((np.bincount(c % 12, minlength=12) + 1.0) / (len(c) + 12))
    lv, rv = left[(left >= 0) & (left < HOLD)], right[(right >= 0) & (right < HOLD)]
    bars = (i0 + t) // STEPS_PER_BAR
    for j, k in enumerate(KS):
        p = n + k
        seam = [abs(p[0] - lv[-1])] if len(lv) else []
        seam += [abs(p[-1] - rv[0])] if len(rv) else []
        hit = [(q - chord[b][0]) % 12 in CHORD_TONES[QUALITIES[chord[b][1]]]
               for q, b in zip(p, bars) if chord[b][1] != 0]
        out[j] = (logp[p % 12].mean(), -((p.mean() - c.mean()) / 12) ** 2, -np.mean(seam) / 12 if seam else 0,
                  np.mean(hit) if hit else 0)
    return out


def collect(loader, songs):
    """-> [{d, mel, mask, f, song}]"""
    out = []
    for b in loader:
        for mel, mask, hum, chord in zip(b["target"][..., MEL].numpy(), b["mask"].numpy(), b["hum"].numpy(),
                                         b["chord"].numpy()):
            d = draft(hum[mask])
            out.append({"d": d, "mel": mel, "mask": mask, "f": features(d, mel, mask, chord), "song": songs[len(out)]})
    return out


def place(w, k):
    g = w["mel"].copy()
    g[w["mask"]] = shift(w["d"], k)
    return g


def tune_weights(wins, n=3000, seed=0):
    """隨機搜尋 w ≥ 0（和為 1，含單一特徵的角落），最大化驗證集的絕對音高正確率。"""
    hits = np.zeros((len(wins), len(KS)))
    for i, w in enumerate(wins):
        r, s = sounding(w["mel"])[w["mask"]], sounding(w["d"])
        diff = (r - s)[(r >= 0) & (s >= 0)]
        hits[i] = [(diff == k).sum() for k in KS]
    den = sum((sounding(w["mel"])[w["mask"]] >= 0).sum() for w in wins)
    F = np.stack([w["f"] for w in wins])
    rng = np.random.default_rng(seed)
    cand = np.concatenate([np.eye(len(FEATS)), rng.dirichlet(np.full(len(FEATS), 0.5), n)])
    acc = [hits[np.arange(len(wins)), (F @ c).argmax(1)].sum() / den for c in cand]
    b = int(np.argmax(acc))
    return cand[b], float(acc[b]), hits.max(1).sum() / den


@torch.no_grad()
def generate(model, loader, args, device, chord_on):
    gen, out = torch.Generator(device).manual_seed(args.seed), []
    for b in loader:
        x, m, c, h = (b[k].to(device) for k in ("x", "mask", "chord", "hum"))
        on = torch.ones(len(x), dtype=torch.bool, device=device)
        out += list(infill(model, x, m, c, h, on if chord_on else ~on, on, args.temperature, gen,
                           args.rounds)[..., MEL].cpu().numpy())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "eval_autotranspose_v5a1" / "result.json")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {}
    for c in args.checkpoints:
        m, ck = load_model(c, device)
        if ck.get("front", "id") != "id":
            sys.exit(f"{c}：這支腳本只支援 front = id 的 checkpoint")
        models["B_hmidi" if "_hmidi" in str(c) else Path(c).name if len(args.checkpoints) > 2 else "A"] = m
        theta = ck["theta"]

    train = load_records("TRAIN")
    pop = lambda split, **kw: make_pop_loader(split, batch_size=64, num_workers=2, theta=theta, **kw)  # noqa: E731
    ht = {s: exclude_songs(load_records(s), train)[0] for s in ("VALID", "TEST")}
    ht_loader = {s: make_humtrans_loader(r, False, 64, 2, n_bars=8, seed=0) for s, r in ht.items()}
    ht_songs = {s: [music_id(ht[s][i[0]]["name"]) for i in ld.dataset.items] for s, ld in ht_loader.items()}
    pop_songs = lambda ld: [i[0] for i in ld.dataset.items]  # noqa: E731

    val = pop("val", bank=ErrorBank(train), bank_p=1.0, sigma=1.0)
    weights = {}
    for dom, wins in (("pop", collect(val, pop_songs(val))), ("ht", collect(ht_loader["VALID"], ht_songs["VALID"]))):
        w, acc, top = tune_weights(wins)
        weights[dom] = w
        print(f"驗證集 {dom}：{len(wins)} 視窗，權重 {dict(zip(FEATS, w.round(3).tolist()))}，音高 {acc:.3f}（oracle {top:.3f}）")

    tests = {"POP909 test｜真人誤差移植": (pop("test", bank=ErrorBank(load_records("TEST")), bank_p=1.0, sigma=1.0), None, "pop"),
             "POP909 test｜完美哼唱 σ=0": (pop("test", sigma=0.0), None, "pop"),
             "HumTrans TEST｜真人 pYIN": (ht_loader["TEST"], ht_songs["TEST"], "ht")}
    report = {"args": {k: str(v) for k, v in vars(args).items()},
              "weights": {d: dict(zip(FEATS, w.tolist())) for d, w in weights.items()}, "tests": {}}
    for title, (ld, songs, dom) in tests.items():
        wins = collect(ld, songs or pop_songs(ld))
        ids = [w["song"] for w in wins]
        pick = [int(KS[(w["f"] @ weights[dom]).argmax()]) for w in wins]
        best = []
        for w in wins:
            r, s = sounding(w["mel"])[w["mask"]], sounding(w["d"])
            diff = (r - s)[(r >= 0) & (s >= 0)]
            best.append(int(KS[np.argmax([(diff == k).sum() for k in KS])]))
        gens = {"paste_auto": [place(w, k) for w, k in zip(wins, pick)],
                "paste_oracle": [place(w, k) for w, k in zip(wins, best)]}
        for n, m in models.items():
            gens[f"{n}/gen"] = generate(m, ld, args, device, dom == "pop")
        rows = {}
        for n, gs in gens.items():
            sc = [score(g, w["mel"], w["mask"]) for g, w in zip(gs, wins)]
            rows[n] = {k: np.array([s[k] for s in sc], float) for k in METRICS}
        same = np.mean(np.array(pick) == np.array(best))
        print(f"\n== {title}：{len(wins)} 視窗、{len(set(ids))} 首；自動對調選中最佳移調 {same:.1%}，"
              f"差八度也算 {np.mean((np.array(pick) - np.array(best)) % 12 == 0):.1%}")
        print(f"{'':14s}" + "".join(f"{k:>9s}" for k in METRICS))
        rep = {"windows": len(wins), "songs": len(set(ids)), "k_correct": float(same), "table": {}, "minus_auto": {}}
        for n, r in rows.items():
            rep["table"][n] = {k: mean(r[k]) for k in METRICS}
            print(f"{n:14s}" + "".join(f"{v:9.3f}" for v in rep["table"][n].values()))
        for n in rows:
            if "/" in n:
                d = rep["minus_auto"][n] = {k: diff_ci(rows[n][k], ids, rows["paste_auto"][k], ids) for k in METRICS}
                print(f"  {n} − auto  " + "  ".join(f"{k} {v['diff']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]"
                                                     for k, v in d.items()))
        report["tests"][title] = rep
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n結果寫在 {args.out}")


if __name__ == "__main__":
    main()
