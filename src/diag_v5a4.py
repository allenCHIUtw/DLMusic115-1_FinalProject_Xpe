"""【V5A4】診斷（設計稿 (C) 第一步：只要推論，最先做）與移調先驗。式 (36)–(40)。

    python src/diag_v5a4.py decomp runs/<run> …     # (36) 誤差三段拆解：1−A_f = (1−R_q) + (R_q−R_f) + (R_f−A_f)
    python src/diag_v5a4.py ladder runs/<run> …     # (37) 模擬到真人的階梯 A0…A4
    python src/diag_v5a4.py split  runs/<run> …     # (38) 音高誤差與時間誤差分開餵：A(ι_p, ι_t)
    python src/diag_v5a4.py oracle runs/<run> …     # (39) Oracle 移調：G_k = A(k^o) − A(k*)，e_k 四類
    python src/diag_v5a4.py prior                   # (40) HumTrans TRAIN 上 k^o 的次數 → runs/eval_v5a4/k_prior.json

資料：decomp、split、oracle 用 HumTrans VALID 真人哼唱（排除和 TRAIN 同曲者，同 eval_v5a4 --set humtrans）；
      ladder 的 A0–A2 用 POP909_CL val，A3、A4 用同一批 HumTrans VALID 段落。prior 只讀 HumTrans TRAIN。
哼唱條件 --cond 預設 free:0（只做頭尾對齊）；所有階梯用同一個條件，彼此才能相減。
推論參數同 eval_v5a4（預設 = V5A3）；oracle 會同時列出「規則 k*」與「目前推論設定的 k*」。
A = 絕對音高正確率（每格發聲音高，同 eval 的 pitch）；R = 可整段移調的正確率（同 rel）。
(36) 依原式逐視窗取最佳移調再平均（macro）；其餘和 eval 相同，全部視窗合併計算（pooled）。
信賴區間以歌為單位 bootstrap。只看驗證集。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_data_v5a4 import (R_FINE, ErrorBank, HumTransFree, exclude_songs, load_fine,  # noqa: E402
                                      load_records, music_id)
from dataloader.hum_degrade_v5a4 import load_theta, simulate_hum, token_notes  # noqa: E402
from dataloader.hum_draft_v5a4 import KS, W_ALIGNED, apply_k, choose_k, oracle_k, quantize_tokens, sounding  # noqa: E402
from dataloader.hum_warp_v5a4 import WarpParams, make_hum  # noqa: E402
from dataloader.POPloader_v5a4 import HOLD, MEL, STEPS_PER_BAR, POP909FreeHum, _sounding, pack_hum  # noqa: E402
from Models.hum_chord_transformer_v5a4 import load_model  # noqa: E402
from src.eval_v5a4 import ci, hum_sequence, score  # noqa: E402
from src.generate_v5a4 import DecodeCfg, add_decode_args, decode_cfg, infill_v5a4  # noqa: E402
from src.validate import diff_ci, mean, per_song  # noqa: E402

NAMES = ("x", "mask", "chord", "hum", "draft", "k")


# ---------------------------------------------------------------- 資料

def ht_records(split="VALID"):
    recs = load_fine(split)
    return exclude_songs(recs, load_records("TRAIN"))[0] if split != "TRAIN" else recs


def ht_items(recs, args, K, variant="real", theta=None, bank=None, weights=W_ALIGNED):
    """HumTrans 段落 -> 模型輸入（numpy dict）。variant：
    real 真人；sim 用標註模擬（同 POP909 驗證：σ、誤差移植）；p0t0 / p1t0 / p0t1 = (音高, 時間) 各取標註(0)或真人(1)"""
    warp = WarpParams.load(args.warp_fit)
    ds = HumTransFree(recs, mask_bars=args.mask_bars, seed=args.seed, K=K, cond=args.cond, warp=warp, limit=args.limit)
    out = []
    for i in range(len(ds)):
        r, bs, (a, m) = ds.items[i]
        rec, off = ds.records[r], bs * STEPS_PER_BAR
        tok = rec["tokens"][off:off + ds.T].astype(np.int64)
        lo, hi = a * STEPS_PER_BAR, (a + m) * STEPS_PER_BAR
        item = {k: v.numpy() for k, v in ds[i].items()}
        item["song"] = music_id(rec["name"])
        if variant != "real":
            mel, n = tok[lo:hi], hi - lo
            rw = np.random.default_rng((args.seed, r, bs, 4))
            if variant == "sim":
                lead, rs = _sounding(tok[:lo]), np.random.default_rng((args.seed, r, bs, 1))
                if rs.random() < args.bank_p:
                    pitch, onset = bank.transplant(mel, rs, lead_pitch=lead)
                else:
                    pitch, onset = simulate_hum(mel, theta, args.sigma, rs, lead_pitch=lead)
                pitch, onset = make_hum(pitch, onset, token_notes(mel, lead), n, K, 1, args.cond, warp, rw)
            else:
                pitch, onset = mixed_hum(rec, tok, off, lo, hi, variant)
                pitch, onset = make_hum(pitch, onset, token_notes(mel), n, K, R_FINE, args.cond, warp, rw)
            item["hum"], item["draft"], k = pack_hum(pitch, onset, ds.T, K, item["x"][:, MEL], lo, hi, item["chord"], weights)
            item["k"] = np.int64(k)
        out.append(item)
    return out


def mixed_hum(rec, tok, off, lo, hi, variant):
    """式 (38)：細解析度 (n·R,) 的 (pitch, onset)。音高 0 = 標註、1 = 真人逐音中位數；時間 0 = 標註、1 = 真人。"""
    R, n = R_FINE, hi - lo
    sl = slice((off + lo) * R, (off + hi) * R)
    pr, orr = np.asarray(rec["pitch"][sl], float), np.asarray(rec["onset"][sl], bool)
    notes = token_notes(tok[lo:hi])
    pa, oa = np.full(n * R, np.nan), np.zeros(n * R, bool)
    for s, e, p, has in notes:
        pa[s * R:e * R] = p
        oa[s * R] = has
    if variant == "p0t0":
        return pa, oa
    if variant == "p1t0":                                   # 標註的起訖時間，配上真人在這顆音裡的音高中位數
        out = np.full(n * R, np.nan)
        for s, e, p, _ in notes:
            v = pr[s * R:e * R]
            v = v[np.isfinite(v)]
            out[s * R:e * R] = np.median(v) if len(v) else np.nan
        return out, oa & np.isfinite(out)
    if variant == "p0t1":                                   # 真人的有聲與起音，配上標註當下（或最近一顆）的音高
        last = np.full(n * R, np.nan)
        cur = pa[np.isfinite(pa)][0] if np.isfinite(pa).any() else np.nan
        for t in range(n * R):
            cur = pa[t] if np.isfinite(pa[t]) else cur
            last[t] = cur
        out = np.where(np.isfinite(pr), last, np.nan)
        return out, orr & np.isfinite(out)
    raise ValueError(variant)


def pop_items(args, K, path, theta, bank, no_chord=False, no_acc=False, weights=W_ALIGNED):
    """POP909_CL val（式 37 的 A0–A2）。no_chord：選 k* 也看不到和弦。"""
    ds = POP909FreeHum("val", K=K, cond=args.cond, max_stretch=args.max_stretch, sigma=args.sigma, theta=theta, bank=bank,
                       bank_p=args.bank_p, limit=args.limit, seed=args.seed, acc_drop=float(no_acc), chord_path=path,
                       dataset="pop909_cl")
    out = []
    for i in range(len(ds)):
        it = {k: v.numpy() for k, v in ds[i].items()}
        it["song"] = ds.items[i][0]
        if no_chord and not no_acc:
            mask = it["mask"]
            lo, n = int(np.argmax(mask)), int(mask.sum())
            d = it["draft"][:n * K]
            d0 = np.where(d >= 0, d - int(it["k"]), -1)
            k2 = choose_k(d0, it["x"][:, MEL], lo, lo + n, np.zeros_like(it["chord"]), K, weights)
            it["draft"][:n * K], it["k"] = apply_k(d0, k2), np.int64(k2)
        out.append(it)
    return out


# ---------------------------------------------------------------- 推論與評分

@torch.no_grad()
def generate(model, items, cfg, chord_on, args, device):
    gen, seqs, ks = torch.Generator(device).manual_seed(args.seed), [], []
    for s in range(0, len(items), args.batch_size):
        chunk = items[s:s + args.batch_size]
        b = {n: torch.as_tensor(np.stack([it[n] for it in chunk])).to(device) for n in NAMES}
        seq, k = infill_v5a4(model, b, cfg, chord_on, True, gen, return_k=True)
        seqs += list(seq.cpu().numpy())
        ks += k.cpu().tolist()
    return seqs, np.array(ks)


def scores(seqs, items, K):
    sc = [score(g, it["target"] if g.ndim == 2 else it["target"][:, MEL], it["mask"], it["chord_ref"],
                hum_sequence(it["hum"][:int(it["mask"].sum()) * K])) for g, it in zip(seqs, items)]
    return {k: np.array([x[k] for x in sc], float) for k in ("pitch", "rel")}


def pooled(v, songs):
    return {"mean": mean(v), "ci95": ci(v, songs)}


def macro_ci(vals, songs, n_boot=1000):
    """逐視窗比例的平均（式 36 的 1/W Σ），以歌為單位 bootstrap。vals (W,) 可含 nan。"""
    vals, songs = np.asarray(vals, float), np.asarray(songs)
    ok = np.isfinite(vals)
    vals, songs = vals[ok], songs[ok]
    uniq = sorted(set(songs))
    sums = np.array([[vals[songs == s].sum(), (songs == s).sum()] for s in uniq])
    boot = sums[np.random.default_rng(0).integers(len(uniq), size=(n_boot, len(uniq)))].sum(1)
    return {"mean": float(vals.mean()), "ci95": [float(q) for q in np.percentile(boot[:, 0] / boot[:, 1], [2.5, 97.5])]}


def ratio(v):
    return np.where(v[:, 1] > 0, v[:, 0] / np.maximum(v[:, 1], 1), np.nan)


def fmt(d):
    return f"{d['mean']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"


def fmt_diff(d):
    return f"{d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"


# ---------------------------------------------------------------- 各項診斷

def do_decomp(args, models, cfg, device):
    recs, res = ht_records(), {}
    for name, (m, ck) in models.items():
        K = m.hum_k
        items = ht_items(recs, args, K, weights=ck.get("weights", W_ALIGNED))
        songs = [it["song"] for it in items]
        seqs, _ = generate(m, items, cfg, False, args, device)
        sf = scores(seqs, items, K)
        dp = []
        for it in items:
            L, h = int(it["mask"].sum()), it["hum"][:int(it["mask"].sum()) * K]
            g = it["target"][:, MEL].copy()
            g[it["mask"]] = quantize_tokens(np.where(h[:, 1] > 0, h[:, 0], np.nan), h[:, 2] > 0, int(it["k"]), L, K)
            dp.append(g)
        sq = scores(dp, items, K)
        A, Rf, Rq = ratio(sf["pitch"]), ratio(sf["rel"]), ratio(sq["rel"])
        terms = {"1−A_f": 1 - A, "節奏量化也錯 1−R_q": 1 - Rq, "走向與節奏 R_q−R_f": Rq - Rf, "移調 R_f−A_f": Rf - A}
        res[name] = {k: macro_ci(v, songs) for k, v in terms.items()} | {"windows": len(items), "songs": len(set(songs))}
        print(f"\n[{name}] HumTrans VALID 真人，{args.cond}，{len(items)} 視窗、{len(set(songs))} 首（逐視窗平均）")
        for k, v in res[name].items():
            if isinstance(v, dict):
                print(f"  {k:22s}{fmt(v)}")
    return res


def do_ladder(args, models, cfg, device):
    theta_bank = ErrorBank(load_records("TRAIN"))
    recs, res = ht_records(), {}
    for name, (m, ck) in models.items():
        K, path, w = m.hum_k, ck.get("chord_path", "bar"), ck.get("weights", W_ALIGNED)
        theta = ck.get("theta")
        rungs = {"A0 POP909 完整": (pop_items(args, K, path, theta, theta_bank, weights=w), True),
                 "A1 不給和弦": (pop_items(args, K, path, theta, theta_bank, no_chord=True, weights=w), False),
                 "A2 再拿掉伴奏": (pop_items(args, K, path, theta, theta_bank, no_acc=True, weights=w), False),
                 "A3 HumTrans 曲目、模擬哼唱": (ht_items(recs, args, K, "sim", theta, theta_bank, w), False),
                 "A4 HumTrans 真人": (ht_items(recs, args, K, weights=w), False)}
        rows = {}
        for rung, (items, chord_on) in rungs.items():
            seqs, _ = generate(m, items, cfg, chord_on, args, device)
            songs = [it["song"] for it in items]
            rows[rung] = (scores(seqs, items, K)["pitch"], songs)
        keys = list(rows)
        res[name] = {k: pooled(*rows[k]) | {"windows": len(rows[k][1])} for k in keys}
        labels = ("拿掉和弦", "拿掉伴奏", "換成 HumTrans 曲目", "模擬哼唱→真人哼唱")
        steps = {}
        for (a, b), lab in zip(zip(keys, keys[1:]), labels):
            same = rows[a][1] == rows[b][1]
            steps[lab] = (diff_ci(rows[a][0], rows[a][1], rows[b][0], rows[b][1]) if same
                          else {"diff": res[name][a]["mean"] - res[name][b]["mean"], "ci95": [float("nan")] * 2})
        res[name]["steps"] = steps
        print(f"\n[{name}] 階梯（式 37），{args.cond}，絕對音高正確率")
        for k in keys:
            print(f"  {k:26s}{fmt(res[name][k])}  （{res[name][k]['windows']} 視窗）")
        for lab, d in steps.items():
            print(f"  {lab:26s}掉 {fmt_diff(d)}" + ("" if d["ci95"][0] == d["ci95"][0] else "（兩邊視窗不同，沒有配對信賴區間）"))
    return res


def do_split(args, models, cfg, device):
    recs, res = ht_records(), {}
    for name, (m, ck) in models.items():
        K, w = m.hum_k, ck.get("weights", W_ALIGNED)
        rows, songs = {}, None
        for v in ("p0t0", "p1t0", "p0t1", "real"):
            items = ht_items(recs, args, K, v, weights=w)
            songs = [it["song"] for it in items]
            seqs, _ = generate(m, items, cfg, False, args, device)
            rows[v] = scores(seqs, items, K)["pitch"]
        A = {v: pooled(rows[v], songs) for v in rows}
        dp = diff_ci(rows["p0t0"], songs, rows["p1t0"], songs)
        dt = diff_ci(rows["p0t0"], songs, rows["p0t1"], songs)
        both = diff_ci(rows["p0t0"], songs, rows["real"], songs)
        inter = both["diff"] - dp["diff"] - dt["diff"]
        res[name] = {"A": A, "delta_p": dp, "delta_t": dt, "delta_both": both, "delta_pxt": inter}
        print(f"\n[{name}] 式 (38)，HumTrans VALID，{args.cond}，{len(songs)} 視窗")
        for v, lab in (("p0t0", "A(0,0) 標註音高＋標註時間"), ("p1t0", "A(1,0) 真人音高＋標註時間"),
                       ("p0t1", "A(0,1) 標註音高＋真人時間"), ("real", "A(1,1) 真人")):
            print(f"  {lab:24s}{fmt(A[v])}")
        print(f"  Δp 音高誤差造成    {fmt_diff(dp)}\n  Δt 時間誤差造成    {fmt_diff(dt)}\n  Δp×t 交互作用     {inter:+.3f}")
    return res


def k_category(e):
    e = np.asarray(e)
    return {"選對 0": float(np.mean(e == 0)), "八度錯 ±12、±24": float(np.mean(np.isin(e, (-24, -12, 12, 24)))),
            "四五度錯 ±5、±7": float(np.mean(np.isin(e, (-7, -5, 5, 7)))),
            "其他": float(np.mean(~np.isin(e, (0, -24, -12, 12, 24, -7, -5, 5, 7))))}


def do_oracle(args, models, cfg, device):
    recs, res = ht_records(), {}
    for name, (m, ck) in models.items():
        K, w = m.hum_k, ck.get("weights", W_ALIGNED)
        items = ht_items(recs, args, K, weights=w)
        keep, ko = [], []
        for it in items:
            n = int(it["mask"].sum())
            d = it["draft"][:n * K]
            d0 = np.where(d >= 0, d - int(it["k"]), -1)
            o = oracle_k(d0, sounding(it["target"][:, MEL])[it["mask"]], K)
            if o is not None:
                keep.append(it)
                ko.append(o)
        items, ko = keep, np.array(ko)
        songs = [it["song"] for it in items]
        seqs, k_used = generate(m, items, cfg, False, args, device)
        forced = []
        for it, o in zip(items, ko):
            f = dict(it)
            n = int(it["mask"].sum())
            d = it["draft"][:n * K]
            f["draft"] = it["draft"].copy()
            f["draft"][:n * K] = apply_k(np.where(d >= 0, d - int(it["k"]), -1), int(o))
            f["k"] = np.int64(o)
            forced.append(f)
        fcfg = DecodeCfg(**{**cfg.__dict__, "lam": 0.0, "k_prior": None})
        seq_o, _ = generate(m, forced, fcfg, False, args, device)
        a_used, a_or = scores(seqs, items, K)["pitch"], scores(seq_o, forced, K)["pitch"]
        k_rule = np.array([int(it["k"]) for it in items])
        res[name] = {"A_kstar": pooled(a_used, songs), "A_oracle": pooled(a_or, songs),
                     "G_k": diff_ci(a_or, songs, a_used, songs), "e_k_used": k_category(k_used - ko),
                     "e_k_rule": k_category(k_rule - ko), "windows": len(items)}
        print(f"\n[{name}] 式 (39)，HumTrans VALID 真人，{args.cond}，{len(items)} 視窗")
        print(f"  A(k*)  {fmt(res[name]['A_kstar'])}\n  A(k^o) {fmt(res[name]['A_oracle'])}\n  G_k    {fmt_diff(res[name]['G_k'])}")
        for tag in ("e_k_rule", "e_k_used"):
            print(f"  {'規則 k*' if tag == 'e_k_rule' else '目前推論的 k*'}：" + "、".join(f"{k} {v:.1%}" for k, v in res[name][tag].items()))
    return res


def do_prior(args):
    recs = load_fine("TRAIN")
    ban = {music_id(r["name"]) for r in load_fine("VALID")}
    recs = [r for r in recs if music_id(r["name"]) not in ban]
    warp = WarpParams.load(args.warp_fit)
    ds = HumTransFree(recs, mask_bars=args.mask_bars, seed=args.seed, K=4, cond=args.cond, warp=warp,
                      limit=args.limit or 20000)
    counts = np.zeros(len(KS))
    for i in range(len(ds)):
        it = ds[i]
        n = int(it["mask"].sum())
        d = it["draft"][:n * 4].numpy()
        o = oracle_k(np.where(d >= 0, d - int(it["k"]), -1), sounding(it["target"][:, MEL].numpy())[it["mask"].numpy()], 4)
        if o is not None and KS[0] <= o <= KS[-1]:
            counts[o - KS[0]] += 1
    alpha = args.alpha
    logp = np.log((counts + alpha) / (counts + alpha).sum())
    out = args.out or ROOT / "runs" / "eval_v5a4" / "k_prior.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"KS": KS.tolist(), "counts": counts.tolist(), "alpha": alpha, "log_prior": logp.tolist(),
                               "windows": int(counts.sum()), "cond": args.cond,
                               "note": "HumTrans TRAIN（排除 VALID 同曲）上 k^o 的次數；式 (40)。只適合聽著原曲哼的情況，主任務請用均勻先驗"},
                              indent=1))
    top = np.argsort(-counts)[:6]
    print(f"{int(counts.sum())} 段；最常見的 k^o：" + "、".join(f"{KS[i]:+d}（{counts[i] / counts.sum():.1%}）" for i in top))
    print(f"寫入 {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["decomp", "ladder", "split", "oracle", "prior"])
    p.add_argument("checkpoints", type=Path, nargs="*")
    p.add_argument("--names", nargs="+")
    p.add_argument("--cond", default="free:0")
    p.add_argument("--mask-bars", type=int, nargs="+", default=[2, 4])
    p.add_argument("--max-stretch", type=float, default=1.25)
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--bank-p", type=float, default=1.0)
    p.add_argument("--warp-fit", type=Path)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--alpha", type=float, default=1.0, help="prior 的平滑")
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path)
    add_decode_args(p)
    args = p.parse_args()
    if args.what == "prior":
        return do_prior(args)
    if not args.checkpoints:
        sys.exit("要給至少一個 checkpoint")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaded = [load_model(c, device) for c in args.checkpoints]
    names = args.names or [c.name for c in args.checkpoints]
    models = dict(zip(names, loaded))
    cfg = decode_cfg(args, args.temperature, args.rounds, loaded[0][1].get("weights", W_ALIGNED))
    print(f"推論設定：{cfg.describe()}")
    res = {"decomp": do_decomp, "ladder": do_ladder, "split": do_split, "oracle": do_oracle}[args.what](args, models, cfg, device)
    out = args.out or ROOT / "runs" / "eval_v5a4" / f"diag_{args.what}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "decode": cfg.describe(),
                                                 "result": res}, indent=1, ensure_ascii=False, default=float))
    print(f"\n結果寫在 {out}/result.json")


if __name__ == "__main__":
    main()
