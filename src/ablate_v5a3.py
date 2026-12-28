"""V5A3 推論端消融（不用重訓）：同一個模型、同一批視窗，只改推論時給什麼。

    python src/ablate_v5a3.py runs/v5a3-a2_cl_token_s0                 # 用 gpu run 送出
    python src/ablate_v5a3.py runs/v5a3-a2_cl_token_s0 --limit 8 --device cpu   # 冒煙測試

兩組資料（都只看驗證集）
    pop  POP909_CL val，模擬哼唱（--pop-cond，預設 free:0.5；σ = 1、誤差移植 0.5，同 eval 的標準設定）；有和弦、有伴奏
    ht   HumTrans VALID 真人哼唱（--ht-cond，預設 free:0；排除和 TRAIN 同曲者）；HumTrans 本來就沒有和弦與伴奏

變體（每個都和「full」在同一批視窗上配對比較，信賴區間以歌為單位 bootstrap）
    full         正常推論（= V5A3 推論）
    hum_off      關掉哼唱（只靠前後文與和弦）
    hum_shuffle  哼唱換成另一個同長度視窗的哼唱（k* 依本視窗的前後文重選）：模型是否真的在聽「這段」哼唱
    chord_off    關掉和弦，k* 也不看和弦（只有 pop；同原型的 chord_on=False）
    copy_only    PitchCopy 閘門固定 g = 0：起音音高完全照抄哼唱草稿
    model_only   PitchCopy 閘門固定 g = 1：等於推論時拿掉 PitchCopy
    oracle_k     k* 換成用答案算的最佳移調 k^o（上限；只算找得到 k^o 的視窗）

指標：pitch 絕對音高、rel 最佳整段移調後的音高、onF 起音 F1、chord 和弦音比例（ht 沒有和弦，不算）。
"""
import argparse
import json
import sys
from copy import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_data_v5a4 import ErrorBank, load_records  # noqa: E402
from dataloader.hum_draft_v5a4 import W_ALIGNED, apply_k, choose_k, oracle_k, sounding  # noqa: E402
from dataloader.POPloader_v5a4 import MEL  # noqa: E402
from Models.hum_chord_transformer_v5a4 import load_model  # noqa: E402
from src.diag_v5a4 import NAMES, ht_items, ht_records, pop_items  # noqa: E402
from src.eval_v5a4 import ci, hum_sequence, score  # noqa: E402
from src.generate_v5a4 import DecodeCfg, infill_v5a4  # noqa: E402
from src.validate import diff_ci, mean  # noqa: E402

METRICS = ("pitch", "rel", "onF", "chord")


class _ConstGate(nn.Module):
    def __init__(self, z):
        super().__init__()
        self.z = z

    def forward(self, h):
        return h.new_full((*h.shape[:-1], 1), self.z).float()


@torch.no_grad()
def generate(model, items, cfg, chord_on, hum_on, args, device, gate=None):
    orig = model.copy.gate if model.copy is not None else None
    if gate is not None:
        if orig is None:
            raise ValueError("這個模型沒有 PitchCopy")
        model.copy.gate = _ConstGate(gate)
    try:
        g, out = torch.Generator(device).manual_seed(args.seed), []
        for s in range(0, len(items), args.batch_size):
            chunk = items[s:s + args.batch_size]
            b = {n: torch.as_tensor(np.stack([it[n] for it in chunk])).to(device) for n in NAMES}
            out += list(infill_v5a4(model, b, cfg, chord_on, hum_on, g).cpu().numpy())
        return out
    finally:
        if gate is not None:
            model.copy.gate = orig


def window_scores(seqs, items, K):
    sc = [score(g, it["target"], it["mask"], it["chord_ref"], hum_sequence(it["hum"][:int(it["mask"].sum()) * K]))
          for g, it in zip(seqs, items)]
    return {k: np.array([x[k] for x in sc], float) for k in METRICS}


def _redo_k(it, d0, K, w, no_chord):
    n, lo = int(it["mask"].sum()), int(np.argmax(it["mask"]))
    chord = np.zeros_like(it["chord"]) if no_chord else it["chord"]
    k = choose_k(d0, it["x"][:, MEL], lo, lo + n, chord, K, w)
    f = dict(it)
    f["draft"] = it["draft"].copy()
    f["draft"][:n * K], f["k"] = apply_k(d0, k), np.int64(k)
    return f


def _d0(it, K):
    n = int(it["mask"].sum())
    d = it["draft"][:n * K]
    return np.where(d >= 0, d - int(it["k"]), -1)


def shuffled(items, K, w, seed):
    """每個視窗換上另一個同長度視窗的哼唱（不同首歌優先）。回傳 (新 items, 用到的原 index)。"""
    rng, by_n = np.random.default_rng(seed), {}
    for i, it in enumerate(items):
        by_n.setdefault(int(it["mask"].sum()), []).append(i)
    out, keep = [], []
    for idx in by_n.values():
        if len(idx) < 2:
            continue
        perm = np.array(idx)[rng.permutation(len(idx))]
        donor = dict(zip(perm, np.roll(perm, 1)))
        for i in idx:
            j = donor[i]
            f = dict(items[i])
            f["hum"] = items[j]["hum"].copy()
            f["draft"], f["k"] = items[j]["draft"].copy(), items[j]["k"]
            out.append(_redo_k(f, _d0(f, K), K, w, no_chord=not items[i]["chord"].any()))
            keep.append(i)
    order = np.argsort(keep)
    return [out[o] for o in order], [keep[o] for o in order]


def oracle(items, K):
    out, keep = [], []
    for i, it in enumerate(items):
        d0 = _d0(it, K)
        o = oracle_k(d0, sounding(it["target"][:, MEL])[it["mask"]], K)
        if o is None:
            continue
        f = dict(it)
        f["draft"] = it["draft"].copy()
        f["draft"][:len(d0)], f["k"] = apply_k(d0, int(o)), np.int64(o)
        out.append(f)
        keep.append(i)
    return out, keep


def run_set(name, items, items_nochord, model, cfg, K, w, args, device, chord_avail):
    songs = np.array([it["song"] for it in items])
    full = window_scores(generate(model, items, cfg, chord_avail, True, args, device), items, K)
    variants = {"hum_off": (items, list(range(len(items))), dict(chord_on=chord_avail, hum_on=False)),
                "hum_shuffle": (*shuffled(items, K, w, args.seed), dict(chord_on=chord_avail, hum_on=True)),
                "copy_only": (items, list(range(len(items))), dict(chord_on=chord_avail, hum_on=True, gate=-30.0)),
                "model_only": (items, list(range(len(items))), dict(chord_on=chord_avail, hum_on=True, gate=30.0)),
                "oracle_k": (*oracle(items, K), dict(chord_on=chord_avail, hum_on=True))}
    if chord_avail:
        variants["chord_off"] = (items_nochord, list(range(len(items))), dict(chord_on=False, hum_on=True))
    res = {"windows": len(items), "full": {m: {"mean": mean(full[m]), "ci95": ci(full[m], songs)} for m in METRICS}}
    print(f"\n[{name}] {len(items)} 視窗（{len(set(songs))} 首歌）")
    print(f"  {'':12s}" + "".join(f"{m:>26s}" for m in METRICS))
    print(f"  {'full':12s}" + "".join(f"{res['full'][m]['mean']:26.3f}" for m in METRICS))
    for v, (its, keep, kw) in variants.items():
        sc = window_scores(generate(model, its, cfg, args=args, device=device, **kw), its, K)
        s, base = songs[keep], {m: full[m][keep] for m in METRICS}
        row = {"windows": len(its)}
        for m in METRICS:
            d = diff_ci(sc[m], s, base[m], s) if np.isfinite(mean(sc[m])) else {"diff": float("nan"), "ci95": [float("nan")] * 2}
            row[m] = {"mean": mean(sc[m]), "minus_full": d}
        res[v] = row
        cells = "".join(f"{row[m]['mean']:8.3f} {row[m]['minus_full']['diff']:+.3f}[{row[m]['minus_full']['ci95'][0]:+.3f},{row[m]['minus_full']['ci95'][1]:+.3f}]"
                        if np.isfinite(row[m]["mean"]) else f"{'—':>26s}" for m in METRICS)
        print(f"  {v:12s}{cells}" + (f"  （{len(its)} 視窗）" if len(its) != len(items) else ""))
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--sets", nargs="+", default=["pop", "ht"], choices=["pop", "ht"])
    p.add_argument("--pop-cond", default="free:0.5")
    p.add_argument("--ht-cond", default="free:0")
    p.add_argument("--mask-bars", type=int, nargs="+", default=[2, 4])
    p.add_argument("--max-stretch", type=float, default=1.25)
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--bank-p", type=float, default=0.5)
    p.add_argument("--warp-fit", type=Path)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("要求 cuda 但 PyTorch 用不到 GPU（請用 gpu run 送出）")
    model, ck = load_model(args.checkpoint, args.device)
    K, path, w, theta = model.hum_k, ck.get("chord_path", "bar"), ck.get("weights", W_ALIGNED), ck.get("theta")
    cfg = DecodeCfg(temps=(args.temperature,) * 4, rounds=args.rounds)          # = V5A3 推論
    print(f"{args.checkpoint} on {args.device}；推論 {cfg.describe()}")
    res = {}
    if "pop" in args.sets:
        a = copy(args)
        a.cond = args.pop_cond
        bank = ErrorBank(load_records("TRAIN"))
        items = pop_items(a, K, path, theta, bank, weights=w)
        nochord = pop_items(a, K, path, theta, bank, no_chord=True, weights=w)
        res["pop"] = run_set(f"POP909_CL val，模擬哼唱 {a.cond}", items, nochord, model, cfg, K, w, args, args.device, True)
    if "ht" in args.sets:
        a = copy(args)
        a.cond = args.ht_cond
        items = ht_items(ht_records(), a, K, weights=w)
        res["ht"] = run_set(f"HumTrans VALID 真人哼唱 {a.cond}", items, None, model, cfg, K, w, args, args.device, False)
    out = args.out or ROOT / "runs" / "eval_v5a3" / f"ablate_{args.checkpoint.name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "result": res},
                                                indent=1, ensure_ascii=False, default=float))
    print(f"\n結果寫在 {out}/result.json")


if __name__ == "__main__":
    main()
