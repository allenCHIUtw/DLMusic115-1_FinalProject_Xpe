"""把 metrics.json、fad.json、fmd.json 整理成 markdown 表格與勝負表。勝負 = 同一批段落的成對差異，以歌為單位重抽，Holm 校正後 p < .05 才算。

    python summary.py            -> <out>/summary.md
"""
import json
import math
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("STRICT_OUT", HERE.parents[2] / "runs" / "strict_compare"))
M, FAD, FMD = (json.loads((OUT / f"{n}.json").read_text()) for n in ("metrics", "fad", "fmd"))
S = M["systems"]
NAME = {"original": "原曲", "copy_prev4": "複製前 4 小節（不用模型）", "other_song": "貼另一首歌", "blank": "什麼都不補", "rwkv_ctx": "MIDI-RWKV", "amt_medium": "Anticipatory Music Transformer",
        "ca2": "Composer's Assistant 2", "ca2_ft": "Composer's Assistant 2＋同資料微調", "ca2_acc": "Composer's Assistant 2", "ca2_acc_ft": "Composer's Assistant 2＋同資料微調",
        "rwkv_gt": "MIDI-RWKV（照官方，給答案提示）", "rwkv_gt_c16": "MIDI-RWKV（照官方，給答案提示、前後各 16 小節）", "rwkv_ctx_t02": "MIDI-RWKV，溫度 0.2", "amt_t02": "Anticipatory Music Transformer，溫度 0.2",
        "ca2_t02": "Composer's Assistant 2，溫度 0.2", "v5a2_mel_t1": "v5a2 (Ours)，溫度 1.0", "v5a3_mel_t1": "v5a3 (Ours)，溫度 1.0", "v5a2_mel": "v5a2 (Ours)", "v5a3_mel": "v5a3 (Ours)", "v5a2_ctx": "v5a2 (Ours)",
        "v5a3_ctx": "v5a3 (Ours)", "v5a2_chord": "v5a2 (Ours)＋A 曲和弦", "v5a3_chord": "v5a3 (Ours)＋A 曲和弦", "v5a2_hum": "v5a2 (Ours)＋A 曲和弦＋哼唱", "v5a3_hum": "v5a3 (Ours)＋A 曲和弦＋哼唱"}
TABLES = {"表 1　只給旋律（前 6＋挖空 4＋後 6 小節）": ("original", "rwkv_ctx", "amt_medium", "ca2", "ca2_ft", "v5a2_mel", "v5a3_mel", "copy_prev4", "other_song", "blank"),
          "表 2　旋律＋伴奏的前後文": ("original", "ca2_acc", "ca2_acc_ft", "v5a2_ctx", "v5a3_ctx", "copy_prev4", "other_song"),
          "表 3　Ours 給更多輸入（不能和外部模型比）": ("v5a2_ctx", "v5a3_ctx", "v5a2_chord", "v5a3_chord", "v5a2_hum", "v5a3_hum"),
          "表 4　溫度對調（穩健性）": ("rwkv_ctx_t02", "amt_t02", "ca2_t02", "v5a2_mel", "v5a3_mel", "rwkv_ctx", "amt_medium", "ca2", "v5a2_mel_t1", "v5a3_mel_t1"),
          "表 5　MIDI-RWKV 官方做法（把答案的音數、音長當提示）": ("rwkv_ctx", "rwkv_gt", "rwkv_gt_c16")}
BLOCKS = {"只給旋律": (("v5a2_mel", "v5a3_mel"), ("rwkv_ctx", "amt_medium", "ca2", "ca2_ft", "copy_prev4")),
          "旋律＋伴奏": (("v5a2_ctx", "v5a3_ctx"), ("ca2_acc", "ca2_acc_ft", "copy_prev4"))}


def runs(db, k, scope="gap"):
    return [v for n, v in db.get(scope, {}).items() if n.rsplit("_s", 1)[0] == k]


def frechet(db, k, ref="truth", scope="gap"):
    v = [x[ref] for x in runs(db, k, scope)]
    return float(np.mean(v)) if v else math.nan


def num(v, n):
    return "—" if math.isnan(v) else f"{v:.{n}f}"


def row(k):
    s = S[k]
    g = lambda c: s[c]["mean"]
    return (f"| {NAME[k]} | {g('H'):.2f}±{s['H']['sd']:.2f} | {g('dH'):.2f} | {g('GS'):.3f}±{s['GS']['sd']:.2f} | {g('dGS'):.3f} | {g('D'):.1f}±{s['D']['sd']:.1f} | {g('D_per'):.2f} | "
            f"{num(abs(frechet(FAD, k)), 3)} | {num(abs(frechet(FMD, k, scope='full')), 1)} | {g('F1'):.3f} | {g('n'):.1f} | {g('blank'):.1%} |")


out = [f"{M['n']} 段、{M['songs']} 首歌；每個模型 {max(v['seeds'] for v in S.values())} 個種子平均；± 為段落間標準差", "", "FAD 只算補出的 4 小節；FMD 算前後文＋補出段共 16 小節（只算 4 小節看不出接不接得上）；參考組都是測試段落自己的原曲。其他算法見最後一張表。", ""]
for t, ks in TABLES.items():
    ks = [k for k in ks if k in S]
    out += [f"### {t}", "", "| 系統 | H | H 離原曲 ↓ | GS | GS 離原曲 ↓ | D ↓ | D／音 ↓ | FAD ↓ | FMD ↓ | F1 ↑ | 音數 | 空段 |", "|---|---|---|---|---|---|---|---|---|---|---|---|", *map(row, ks), ""]

LAB = {"dH": "H", "dGS": "GS", "D_per": "D／音", "FAD": "FAD", "FMD": "FMD", "F1": "F1"}
for block, (O, E) in BLOCKS.items():
    T = [{"o": t["ours"], "e": t["other"], "c": t["metric"], "d": t["diff"] * (1 if t["metric"] == "F1" else -1), "ci": t["ci"], "p": t["p"]} for t in M["tests"] if t["block"] == block and t["other"] in E]
    for c, db, sc in (("FAD", FAD, "gap"), ("FMD", FMD, "full")):
        for o in O:
            for e in E:
                a, b = ([x["boot"] for x in runs(db, k, sc) if x.get("boot")] for k in (o, e))
                if a and b:
                    v = np.mean(a, 0) - np.mean(b, 0)
                    d = frechet(db, o, scope=sc) - frechet(db, e, scope=sc)
                    T.append({"o": o, "e": e, "c": c, "d": -d, "ci": np.percentile(v, [2.5, 97.5]).tolist(), "p": math.erfc(abs(d) / v.std() / math.sqrt(2))})
    prev = 0
    for i, t in enumerate(sorted(T, key=lambda t: t["p"])):                  # Holm
        prev = t["h"] = max(prev, min(1, t["p"] * (len(T) - i)))
    out += [f"### 勝負：{block}（勝 = Ours 顯著較好；平 = 沒有顯著差異；共 {len(T)} 次檢定）", "", "| Ours 對上 | " + " | ".join(LAB.values()) + " |", "|---|" + "---|" * len(LAB)]
    for o in O:
        for e in E:
            c = {t["c"]: "平" if t["h"] >= 0.05 else "勝" if t["d"] > 0 else "敗" for t in T if (t["o"], t["e"]) == (o, e)}
            if c:
                out.append(f"| {NAME[o]} vs {NAME[e]} | " + " | ".join(c.get(k, "—") for k in LAB) + " |")
    out.append("")
PAPERS = (("論文裡的原曲", "2.78±0.89", "0.70±0.09", "0"), ("Structure-Aware Infilling", "2.75±0.80", "0.70±0.08", "25.73±19.45"), ("VLI", "3.47±1.57", "0.67±0.09", "49.40±25.12"),
          ("Music Transition Transformer", "9.87±4.64", "0.64±0.09", "65.41±38.00"))
out += ["### 論文公布的 H、GS、D（同樣是 POP909 旋律、前 6＋挖空 4＋後 6 小節、同公式；但測試段落是論文自己的 156 段，只能參考）", "", "| 系統 | H | GS | D |", "|---|---|---|---|",
        *("| " + " | ".join(x) + " |" for x in PAPERS), *(f"| {n}（我們的 {M['n']} 段） | " + " | ".join(f"{S[k][c]['mean']:.2f}±{S[k][c]['sd']:.2f}" for c in ("H", "GS", "D")) + " |"
          for n, k in (("原曲", "original"), ("v5a2 (Ours)", "v5a2_mel"), ("v5a3 (Ours)", "v5a3_mel"), ("複製前 4 小節", "copy_prev4"))), ""]
out += ["### FAD、FMD 換參考組（檢查名次）", "", "| 系統 | " + " | ".join(f"{m} {n} 小節，參考＝{r}" for m in ("FAD", "FMD") for n in (4, 16) for r in ("測試段落的原曲", "訓練集歌曲")) + " |", "|---" * 9 + "|"]
for k in dict.fromkeys(k for ks in list(TABLES.values())[:2] for k in ks if k in S):
    out.append(f"| {NAME[k]}{'（＋伴奏）' if k.endswith(('_ctx', '_acc', '_acc_ft')) and k != 'rwkv_ctx' else ''} | "
               + " | ".join(num(frechet(db, k, r, sc), n) for db, ns in ((FAD, (3, 4)), (FMD, (1, 1))) for sc, n in zip(("gap", "full"), ns) for r in ("truth", "train")) + " |")
(OUT / "summary.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
