"""【V5A4】主任務評估：A 曲挖空＋B 曲真人哼唱（設計稿 (C)「主任務評估」；式 33、48）。

A = POP909_CL 驗證集的視窗（前後文、和弦、遮罩位置都來自 A）；B = HumTrans VALID 的真人哼唱（頭尾對齊到 m 小節）。
每個 B 段配一個遮罩長度相同的 A 視窗（固定種子）。自動移調 k* 用 A 的前後文與和弦選（和實際使用相同）。
沒有「正確答案」：旋律看跟不跟 B 的哼唱，伴奏看和弦音比例是否接近 A 原曲。

指標（只算遮罩區；信賴區間以 B 的歌為單位 bootstrap）
    哼唱遵循（對 B 的標註旋律；B 和 A 不同調，所以音高一律先套「最佳整段移調」，會偏樂觀）
        follow_rel      每格發聲音高正確率（= eval 的 rel）
        follow_noteF1   音符 F1：同一格起音且音高相同（最佳整段移調）
        follow_onF      起音 F1（同一格）；follow_contour 走向距離（越低越好）
    和弦（對 A 曲原段，式 48）
        ctr_<聲部>       和弦音比例（式 33，單和弦／多和弦小節合併）；dctr_<聲部> = 生成 − A 原曲（0 最好）
        jsd_<聲部>       相對根音的音級分佈和 A 原曲的 JSD（全部視窗合併後算；0 最好）
    接得順不順    jump 接縫兩側音程差（半音）；notes 每小節旋律音數（另列 A 原曲與 B 標註）
    沒有做：FMD（需要另外的音樂嵌入模型）。

方法：每個 checkpoint 用 V5A4 推論（--s-c-mel 等，預設 = V5A3）；--also-v5a3 另跑 V5A3 推論；
      直接貼哼唱 = 節奏量化的哼唱（同一個 k*）直接當旋律，沒有伴奏。
--no-chord：推論 ②（前後文四軌仍在，和弦關閉，選 k* 時也看不到和弦）。

    python src/eval_main_v5a4.py runs/v5a2_F4_rel_M_ms1.25_aug_thfit_s0 runs/v5a3-a2_cl_token_s0 --names V5A2 V5A3 \\
        --also-v5a3 --s-c-mel 0.5 --kappa0 1 --out runs/eval_v5a4/main_val
只看驗證集（HumTrans VALID × POP909_CL val）；這個腳本不提供 TEST。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_data_v5a4 import R_FINE, HumTransFree, exclude_songs, load_fine, load_records, music_id  # noqa: E402
from dataloader.hum_degrade_v5a4 import token_notes  # noqa: E402
from dataloader.hum_draft_v5a4 import W_ALIGNED, quantize_tokens, sounding  # noqa: E402
from dataloader.hum_warp_v5a4 import WarpParams, make_hum  # noqa: E402
from dataloader.POPloader import QUALITIES  # noqa: E402
from dataloader.POPloader_v5a4 import (BASS, HARM, HOLD, MEL, NO_HARM, REST, STEPS_PER_BAR, POP909FreeHum,  # noqa: E402
                                       pack_hum)
from Models.hum_chord_transformer_v5a4 import load_model  # noqa: E402
from src.eval_v5a4 import ci, contour, hum_sequence, score  # noqa: E402
from src.generate_v5a4 import DecodeCfg, add_decode_args, decode_cfg, infill_v5a4  # noqa: E402
from src.validate import CHORD_TONES, diff_ci, mean, seam_jumps  # noqa: E402

PARTS = ("melody", "bass", "harm")
PASTE = "直接貼哼唱"
FOLLOW = ("follow_rel", "follow_noteF1", "follow_onF", "follow_contour")
CHORD = (*(f"ctr_{p}" for p in PARTS), *(f"dctr_{p}" for p in PARTS))
ROWS = (*FOLLOW, *CHORD, "jump", "notes")
# 設計稿 (C) 的建議門檻。原本的指標定義待確認，和這裡的算法不一定相同，只當參考
THRESHOLDS = {"哼唱遵循 F1 ≥": 0.303, "和弦音比例與原曲差 ≤": 0.030, "接縫 ≤（半音）": 3.58}


# ---------------------------------------------------------------- 配對

def build_pairs(args, Ks, paths, weights, no_chord, hum_recs=None, a_split="val", limit=None):
    """-> (pairs, b_songs)。pairs[i][(K, path)] = 模型輸入 dict（numpy）；pairs[i]["ref"] = 評分用的 A 原曲、B 標註。
    預設 B = HumTrans VALID（排除和 TRAIN 同曲者）、A = POP909_CL val；調參時（tune_v5a4.py）換成 TRAIN 與 train。
    limit：固定種子隨機抽幾個 B 段。"""
    recs = hum_recs if hum_recs is not None else exclude_songs(load_fine("VALID"), load_records("TRAIN"))[0]
    warp = WarpParams.load(args.warp_fit)
    hb = HumTransFree(recs, mask_bars=args.mask_bars, seed=args.seed, K=1, cond="free:0", warp=warp)
    a_sets = {p: POP909FreeHum(a_split, K=1, cond="free:0", max_stretch=args.max_stretch, mask_bars=args.mask_bars, seed=args.seed,
                               chord_path=p, dataset="pop909_cl", sigma=0.0) for p in paths | {"token"}}
    if a_split == "train":                                   # train 的遮罩原本取用時才抽：改成固定種子，各和弦格式相同
        for ds in a_sets.values():
            ds.items = [(sid, j, seg, b, ds._draw(ds._mask_choices(seg["tokens"][b:b + ds.n_bars]),
                                                np.random.default_rng((args.seed, int(sid), b))))
                        for sid, j, seg, b, _ in ds.items]
    base = a_sets["token"]
    by_m = {}
    for j, it in enumerate(base.items):
        by_m.setdefault(it[4][1], []).append(j)
    pairs, b_songs = [], []
    limit = limit if limit is not None else args.limit
    idx = range(len(hb.items))
    if limit and limit < len(hb.items):
        idx = np.sort(np.random.default_rng(args.seed).choice(len(hb.items), limit, replace=False))
    for i in idx:
        r, bs, (a, m) = hb.items[i]
        rec, off = hb.records[r], bs * STEPS_PER_BAR
        tok = rec["tokens"][off:off + hb.T].astype(np.int64)
        blo, bhi = a * STEPS_PER_BAR, (a + m) * STEPS_PER_BAR
        sl = slice((off + blo) * R_FINE, (off + bhi) * R_FINE)
        j = by_m[m][np.random.default_rng((args.seed, i)).integers(len(by_m[m]))]
        A = {p: {k: v.numpy() for k, v in a_sets[p][j].items()} for p in a_sets}
        t = A["token"]
        mask = t["mask"]
        lo, hi = np.flatnonzero(mask)[[0, -1]]
        hi += 1
        assert hi - lo == bhi - blo, (m, hi - lo)
        pair = {"ref": {"a_target": t["target"], "mask": mask, "chord_ref": t["chord_ref"], "b_mel": tok[blo:bhi],
                        "a_song": base.items[j][0], "b_song": music_id(rec["name"])}}
        for K in Ks:
            pitch, onset = make_hum(rec["pitch"][sl], rec["onset"][sl], token_notes(tok[blo:bhi]), bhi - blo, K, R_FINE,
                                    "free:0", warp, np.random.default_rng((args.seed, r, bs, 4)))
            for p in paths:
                ch = A[p]["chord"]
                hum, draft, k = pack_hum(pitch, onset, len(mask), K, A[p]["x"][:, MEL], lo, hi,
                                         np.zeros_like(ch) if no_chord else ch, weights)
                pair[K, p] = {"x": A[p]["x"], "mask": mask, "chord": ch, "hum": hum, "draft": draft, "k": np.int64(k),
                              "pitch": pitch, "onset": onset}
        pairs.append(pair)
        b_songs.append(pair["ref"]["b_song"])
    return pairs, b_songs


# ---------------------------------------------------------------- 指標

def note_f1_rel(g, b):
    """旋律 token（遮罩區）-> (2·最多配對數, 兩邊音數和)：同一格起音、音高相同，B 可整段移調。"""
    go, bo = np.flatnonzero(g < HOLD), np.flatnonzero(b < HOLD)
    both = np.intersect1d(go, bo)
    best = 0
    if len(both):
        d = g[both] - b[both]
        best = int(np.bincount(d - d.min()).max())
    return 2 * best, len(go) + len(bo)


def rel_pcs(seq, mask, chord):
    """(3, 12)：遮罩區各聲部「相對根音的音級」次數（和 score 的和弦音比例同一組音）。"""
    h = np.zeros((3, 12))
    for q in np.flatnonzero(mask):
        root, quality = chord[q][:2]
        if quality == 0:
            continue
        if seq[q, MEL] < HOLD:
            h[0, (int(seq[q, MEL]) - root) % 12] += 1
        if seq[q, BASS] < HOLD:
            h[1, (int(seq[q, BASS]) - root) % 12] += 1
        for c in range(12):
            if seq[q, HARM] >> c & 1:
                h[2, (c - root) % 12] += 1
    return h


def jsd(p, q):
    p, q = p / max(p.sum(), 1e-12), q / max(q.sum(), 1e-12)
    m = (p + q) / 2
    kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log2(np.where(a > 0, a, 1) / np.where(b > 0, b, 1)), 0)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def score_pair(gen, ref, hum_seq):
    """gen (T, 4) -> {指標: (分子, 分母)}，另回傳 (3, 12) 音級次數。"""
    mask, chord = ref["mask"], ref["chord_ref"]
    tgt = ref["a_target"].copy()
    tgt[mask, MEL] = ref["b_mel"]
    s = score(gen, tgt, mask, chord, hum_seq)
    a = score(ref["a_target"], ref["a_target"], mask, chord, np.zeros(0, int))
    out = {"follow_rel": s["rel"], "follow_onF": s["onF"], "follow_contour": s["contour"],
           "follow_noteF1": note_f1_rel(gen[mask, MEL], ref["b_mel"]), "jump": seam_jumps(gen[:, MEL], mask),
           "notes": (int((gen[mask, MEL] < HOLD).sum()), int(mask.sum()) // STEPS_PER_BAR)}
    for p in PARTS:
        num = s[f"ctr_{p}_single"][0] + s[f"ctr_{p}_multi"][0]
        den = s[f"ctr_{p}_single"][1] + s[f"ctr_{p}_multi"][1]
        ra = a[f"ctr_{p}_single"][0] + a[f"ctr_{p}_multi"][0]
        rd = a[f"ctr_{p}_single"][1] + a[f"ctr_{p}_multi"][1]
        out[f"ctr_{p}"] = (num, den)
        out[f"dctr_{p}"] = (num / den - ra / rd, 1) if den and rd else (0.0, 0)      # 每個視窗一個差值
    return out, rel_pcs(gen, mask, chord)


def pooled_jsd(hists, ref_hists, songs, n_boot=1000):
    """全部視窗合併後的 JSD，以及以歌為單位 bootstrap 的 95% 信賴區間。"""
    hists, ref_hists, songs = np.asarray(hists), np.asarray(ref_hists), np.asarray(songs)
    uniq = sorted(set(songs))
    hs = np.stack([hists[songs == s].sum(0) for s in uniq])
    rs = np.stack([ref_hists[songs == s].sum(0) for s in uniq])
    out = {}
    for k, p in enumerate(PARTS):
        val = jsd(hs[:, k].sum(0), rs[:, k].sum(0))
        if not hs[:, k].sum():
            out[f"jsd_{p}"] = {"mean": float("nan"), "ci95": [float("nan")] * 2}
            continue
        idx = np.random.default_rng(0).integers(len(uniq), size=(n_boot, len(uniq)))
        boot = [jsd(hs[i, k].sum(0), rs[i, k].sum(0)) for i in idx]
        out[f"jsd_{p}"] = {"mean": val, "ci95": [float(q) for q in np.percentile(boot, [2.5, 97.5])]}
    return out


# ---------------------------------------------------------------- 主程式

@torch.no_grad()
def run(model, pairs, key, cfg, chord_on, device, args):
    gen, out, ks = torch.Generator(device).manual_seed(args.seed), [], []
    names = ("x", "mask", "chord", "hum", "draft", "k")
    for s in range(0, len(pairs), args.batch_size):
        chunk = pairs[s:s + args.batch_size]
        b = {n: torch.as_tensor(np.stack([p[key][n] for p in chunk])).to(device) for n in names}
        seq, k = infill_v5a4(model, b, cfg, chord_on, True, gen, return_k=True)
        out += list(seq.cpu().numpy())
        ks += k.cpu().tolist()
    return out, ks


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--names", nargs="+")
    p.add_argument("--also-v5a3", action="store_true", help="每個模型另外用 V5A3 的推論跑一次")
    p.add_argument("--no-chord", action="store_true", help="推論 ②：和弦關閉（前後文四軌仍在）")
    p.add_argument("--mask-bars", type=int, nargs="+", default=[2, 4])
    p.add_argument("--max-stretch", type=float, default=1.25)
    p.add_argument("--warp-fit", type=Path)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--limit", type=int, help="最多幾個 B 段（先試跑用）")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "eval_v5a4" / "main_val")
    add_decode_args(p)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaded = [load_model(c, device) for c in args.checkpoints]
    names = args.names or [c.name for c in args.checkpoints]
    if len(names) != len(loaded):
        sys.exit("--names 的數量要和 checkpoint 相同")
    keyof = {n: (m.hum_k, ck.get("chord_path", "bar")) for n, (m, ck) in zip(names, loaded)}
    weights = loaded[0][1].get("weights", W_ALIGNED)
    cfg = decode_cfg(args, args.temperature, args.rounds, weights)
    neutral = DecodeCfg(temps=(args.temperature,) * 4, rounds=args.rounds, k_weights=tuple(weights))
    chord_on = not args.no_chord

    pairs, songs = build_pairs(args, {k for k, _ in keyof.values()} | {4}, {pa for _, pa in keyof.values()} | {"token"},
                               weights, args.no_chord)
    print(f"{len(pairs)} 對（B：{len(set(songs))} 首 HumTrans VALID；A：{len({q['ref']['a_song'] for q in pairs})} 首 POP909_CL val）"
          f"；和弦{'關閉' if args.no_chord else '開啟'}；V5A4 推論 {cfg.describe()}", flush=True)
    gens, kstar = {}, {}
    q4 = [q[4, "token"] for q in pairs]
    paste = []
    for q, r in zip(q4, (q["ref"] for q in pairs)):
        g = r["a_target"].copy()
        L = int(r["mask"].sum())
        g[r["mask"], MEL] = quantize_tokens(q["pitch"], q["onset"], int(q["k"]), L, 4)
        g[r["mask"], BASS], g[r["mask"], HARM] = REST, NO_HARM
        paste.append(g)
    gens[PASTE] = paste
    for n, (m, _) in zip(names, loaded):
        gens[n], kstar[n] = run(m, pairs, keyof[n], cfg, chord_on, device, args)
        if args.also_v5a3:
            gens[f"{n}·V5A3推論"], kstar[f"{n}·V5A3推論"] = run(m, pairs, keyof[n], neutral, chord_on, device, args)
        print(f"  {n} 完成", flush=True)

    hum_seqs = [hum_sequence(q["hum"][:int(q["mask"].sum()) * 4]) for q in q4]
    rows, hists = {}, {}
    for n, gs in gens.items():
        sc = [score_pair(g, q["ref"], h) for g, q, h in zip(gs, pairs, hum_seqs)]
        rows[n] = {k: np.array([x[0][k] for x in sc], float) for k in ROWS}
        hists[n] = [x[1] for x in sc]
    ref_hists = [rel_pcs(q["ref"]["a_target"], q["ref"]["mask"], q["ref"]["chord_ref"]) for q in pairs]
    reference = {"A 原曲": {"notes": mean(np.array([(int((q["ref"]["a_target"][q["ref"]["mask"], MEL] < HOLD).sum()),
                                                      int(q["ref"]["mask"].sum()) // STEPS_PER_BAR) for q in pairs], float)),
                          "jump": mean(np.array([seam_jumps(q["ref"]["a_target"][:, MEL], q["ref"]["mask"]) for q in pairs], float)),
                          **{f"ctr_{p_}": mean(np.array([(lambda a: (a[f"ctr_{p_}_single"][0] + a[f"ctr_{p_}_multi"][0],
                                                                       a[f"ctr_{p_}_single"][1] + a[f"ctr_{p_}_multi"][1]))(
                              score(q["ref"]["a_target"], q["ref"]["a_target"], q["ref"]["mask"], q["ref"]["chord_ref"], np.zeros(0, int)))
                              for q in pairs], float)) for p_ in PARTS}},
                 "B 標註": {"notes": float(np.mean([(q["ref"]["b_mel"] < HOLD).sum() / (len(q["ref"]["b_mel"]) // STEPS_PER_BAR)
                                                    for q in pairs]))}}
    table = {n: {**{k: {"mean": mean(v), "ci95": ci(v, songs)} for k, v in r.items()},
                 **pooled_jsd(hists[n], ref_hists, songs)} for n, r in rows.items()}
    first = names[0]
    diffs = {n: {k: diff_ci(rows[n][k], songs, rows[first][k], songs) for k in ROWS} for n in rows if n != first}
    v3d = {n: {k: diff_ci(rows[n][k], songs, rows[f"{n}·V5A3推論"][k], songs) for k in ROWS}
           for n in names if f"{n}·V5A3推論" in rows}
    ksame = {n: float(np.mean(np.array(kstar[n]) == np.array(kstar[f"{n}·V5A3推論"]))) for n in names if f"{n}·V5A3推論" in kstar}

    show = ("follow_rel", "follow_noteF1", "follow_onF", "follow_contour", "dctr_melody", "dctr_bass", "dctr_harm", "jump", "notes")
    print(f"\n{'':22s}" + "".join(f"{k:>15s}" for k in show) + f"{'jsd_mel':>10s}{'jsd_bass':>10s}{'jsd_harm':>10s}")
    for n in rows:
        t = table[n]
        print(f"{n:22s}" + "".join(f"{t[k]['mean']:15.3f}" for k in show)
              + "".join(f"{t[f'jsd_{p_}']['mean']:10.3f}" for p_ in PARTS))
    for n, r in reference.items():
        print(f"  參考 {n}：" + "  ".join(f"{k} {v:.3f}" for k, v in r.items()))
    for n, d in v3d.items():
        print(f"  {n}：V5A4 推論 − V5A3 推論（k* 相同的比例 {ksame[n]:.1%}）  " + "  ".join(
            f"{k} {d[k]['diff']:+.3f} [{d[k]['ci95'][0]:+.3f}, {d[k]['ci95'][1]:+.3f}]" for k in show[:7]))
    for n, d in diffs.items():
        if n in names:
            print(f"  {n} − {first}  " + "  ".join(
                f"{k} {d[k]['diff']:+.3f} [{d[k]['ci95'][0]:+.3f}, {d[k]['ci95'][1]:+.3f}]" for k in show[:7]))
    print("  設計稿門檻（只供參考；原本的指標定義待確認）：" + "、".join(f"{k} {v}" for k, v in THRESHOLDS.items()))

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "windows.npz", songs=np.array(songs), k_rule=np.array([q["k"] for q in q4]),
                        **{f"{n}|{k}": v for n, r in rows.items() for k, v in r.items()},
                        **{f"{n}|kstar": np.array(v) for n, v in kstar.items()})
    (args.out / "result.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(args).items()}, "decode": cfg.describe(), "pairs": len(pairs),
         "b_songs": len(set(songs)), "table": table, "reference": reference, "minus_first": diffs,
         "v5a4_minus_v5a3_decode": v3d, "kstar_same_as_v5a3": ksame, "thresholds_reference_only": THRESHOLDS},
        indent=1, ensure_ascii=False))
    print(f"\n結果寫在 {args.out}/（result.json、windows.npz）")


if __name__ == "__main__":
    main()
