"""【V5A1】停損點測試：模型有沒有贏過「pYIN 量化後直接貼上」？

同一批 HumTrans 視窗、同一份 pYIN 哼唱，比較主旋律：
    paste       哼唱在起音處切開，逐音取中位數後四捨五入成半音，直接當旋律 token（無聲 = 休止）
    paste_fill  同上，另把 ≤ 2 格的無聲縫隙用前一個音補滿
    argmax      模型一次前向、每格取最大機率（和 eval_real_nll_v5a1.py 的 acc 相同）
    gen         模型實際生成（MaskGIT，--rounds、--temperature）
    gen_nohum   同上但關掉哼唱
指標（只算遮罩格；CI 以 HumTrans 曲目為單位 bootstrap）：
    tok    token 完全相同的比例（含 HOLD／REST）
    pitch  標註有聲的格子中，發聲音高完全相同的比例（絕對音高）
    rel    同 pitch，但每個視窗先各自取最佳整數移調（哼錯八度或調時較公平）
    onsetF 起音位置的 F1（同一格才算對）

限制：HumTrans 只有旋律，所以和弦與伴奏都關掉，這裡只能比旋律，比不了伴奏。

    python src/eval_paste_baseline_v5a1.py runs/<A> runs/<B> --set test
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_data_v5a1 import exclude_songs, load_records, make_humtrans_loader, music_id  # noqa: E402
from dataloader.hum_degrade_v5a1 import hum_front  # noqa: E402
from dataloader.POPloader_v5a1 import HOLD, MEL, REST, STEPS_PER_BAR  # noqa: E402
from Models.hum_chord_transformer_v5a1 import load_model  # noqa: E402
from src.generate_v5a1 import infill  # noqa: E402
from src.validate import diff_ci, mean  # noqa: E402
from src.validate_v5a1 import sounding  # noqa: E402

METRICS = ("tok", "pitch", "rel", "onsetF")


def paste(pitch, onset, max_gap=0):
    """哼唱 (L,) -> 旋律 token (L,)"""
    q = hum_front(np.asarray(pitch, float), onset, "q")
    out, prev = np.full(len(q), REST, np.int64), None
    for t in range(len(q)):
        if np.isfinite(q[t]):
            p = int(np.clip(q[t], 0, 127))
            out[t] = HOLD if prev == p and not onset[t] else p
            prev = p
        else:
            prev = None
    if max_gap:
        t = 0
        while t < len(out):
            if out[t] != REST:
                t += 1
                continue
            e = t
            while e < len(out) and out[e] == REST:
                e += 1
            if t > 0 and e < len(out) and e - t <= max_gap:
                out[t:e] = HOLD
            t = e
    return out


def score(gen, tgt, mask):
    """整個視窗的旋律 (T,) -> 各指標的 (分子, 分母)"""
    g, r = sounding(gen)[mask], sounding(tgt)[mask]
    n = int((r >= 0).sum())
    d = (g - r)[(g >= 0) & (r >= 0)]
    go, ro = gen[mask] < HOLD, tgt[mask] < HOLD
    return {"tok": (int((gen[mask] == tgt[mask]).sum()), int(mask.sum())),
            "pitch": (int((d == 0).sum()), n),
            "rel": (int(np.bincount(d - d.min()).max()) if len(d) else 0, n),
            "onsetF": (2 * int((go & ro).sum()), int(go.sum() + ro.sum()))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--set", dest="eval_set", choices=["test", "dh440", "valid"], default="test")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    recs = load_records({"valid": "VALID"}.get(args.eval_set, "TEST"), align="dh" if args.eval_set == "dh440" else "orig")
    recs, _ = exclude_songs(recs, load_records("TRAIN"))

    rows, songs = {}, None

    def add(name, gens, data):
        rows[name] = {k: [] for k in METRICS}
        for g, (tgt, mask) in zip(gens, data):
            for k, v in score(g, tgt, mask).items():
                rows[name][k].append(v)
        rows[name] = {k: np.array(v, float) for k, v in rows[name].items()}

    for c in args.checkpoints:
        model, ck = load_model(c, device)
        loader = make_humtrans_loader(recs, False, args.batch_size, 2, n_bars=8, seed=0, front=ck.get("front", "id"))
        ds = loader.dataset
        data, out = [], {"argmax": [], "gen": [], "gen_nohum": []}
        rng = torch.Generator(device).manual_seed(args.seed)
        for b in loader:
            x, mask, chord, hum = (b[k].to(device) for k in ("x", "mask", "chord", "hum"))
            B = len(x)
            off, on = torch.zeros(B, dtype=torch.bool, device=device), torch.ones(B, dtype=torch.bool, device=device)
            with torch.no_grad():
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    lg = model(x, mask, chord, hum, off, on, select=mask)
                am = x.clone()
                am[..., MEL][mask] = lg[MEL].argmax(-1)
                out["argmax"] += list(am[..., MEL].cpu().numpy())
                for key, h in (("gen", on), ("gen_nohum", off)):
                    out[key] += list(infill(model, x, mask, chord, hum, off, h, args.temperature, rng,
                                            args.rounds)[..., MEL].cpu().numpy())
            data += list(zip(b["target"][..., MEL].numpy(), b["mask"].numpy()))
        if songs is None:
            songs = [music_id(recs[r]["name"]) for r, _, _ in ds.items]
            for name, gap in (("paste", 0), ("paste_fill", 2)):
                gens = []
                for (r, bs, spans), (tgt, mask) in zip(ds.items, data):
                    a, m = spans[0]
                    sl = slice((bs + a) * STEPS_PER_BAR, (bs + a + m) * STEPS_PER_BAR)
                    g = tgt.copy()
                    g[mask] = paste(recs[r]["pitch"][sl], recs[r]["onset"][sl], gap)
                    gens.append(g)
                add(name, gens, data)
        tag = "B_hmidi" if "_hmidi" in str(c) else Path(c).name[:28]
        for key, gens in out.items():
            add(f"{tag}/{key}", gens, data)

    print(f"{args.eval_set}：{len(songs)} 個視窗、{len(set(songs))} 首曲目；全部使用 pYIN 哼唱\n")
    print(f"{'':42s}" + "".join(f"{k:>9s}" for k in METRICS))
    for name, r in rows.items():
        print(f"{name:42s}" + "".join(f"{mean(r[k]):9.3f}" for k in METRICS))
    print("\n模型 − paste_fill，95% CI（> 0 = 模型贏）")
    diffs = {}
    for name in rows:
        if "/" not in name:
            continue
        diffs[name] = {k: diff_ci(rows[name][k], songs, rows["paste_fill"][k], songs) for k in METRICS}
        print(f"{name:42s}" + "  ".join(f"{k} {d['diff']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]"
                                        for k, d in diffs[name].items()))
    path = args.out or ROOT / "runs" / "eval_paste_baseline_v5a1" / f"{args.eval_set}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                "table": {n: {k: mean(r[k]) for k in METRICS} for n, r in rows.items()},
                                "minus_paste_fill": diffs}, indent=2, ensure_ascii=False))
    print(f"\n結果寫在 {path}")


if __name__ == "__main__":
    main()
