"""【V5A1】Xpe 版，新增（說明見 README_v5A1.md）。

對已訓練好的 checkpoint 單獨重算 NLL_real（v5A1 式 (14)(17)）：HumTrans 真人哼唱評估集上，
遮罩格旋律的 −log p，有／無真人哼唱各一次，gain = 無哼唱 − 有哼唱（> 0 表示哼唱有幫助）；
另印 argmax 準確率，用來分辨「沒跟哼唱」和「跟了但錯的時候太自信（NLL 爆掉）」。

和 train_v5a1.py 每個 epoch 印的「real mel 有/無 gain」是同一套算法（同一個 HumTransInfilling(train=False)、
同樣關掉和弦、同樣的固定遮罩），差別是：
    - 不用重訓：2026-12-19 修正 Dynamic HumTrans 時間單位後，dh440 的數字要用這支重算
    - 多了以 HumTrans 曲目（musicID）為單位的 bootstrap 95% CI，以及依遮罩長度（2／4 小節）分開的結果
    - --hum-src both 可以同一個模型、同一批視窗比 pYIN 與 HumTrans MIDI 哼唱

    python src/eval_real_nll_v5a1.py runs/v5a1_rel_M_h2_rs0.1_bankA0-full-0.5_s0_aug_thfit --hum-src both
    python src/eval_real_nll_v5a1.py runs/v5a1_..._s0_aug_thfit runs/v5a1_..._hmidi_s0_aug_thfit --set test

輸出：終端機表格，以及 JSON（預設 runs/eval_real_nll_v5a1/<set>.json，或 --out）。
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataloader.hum_data_v5a1 import (CACHE, HUM_SRCS, as_hum_src, exclude_songs, load_records,  # noqa: E402
                                      make_humtrans_loader, music_id)
from dataloader.POPloader_v5a1 import MEL  # noqa: E402
from Models.hum_chord_transformer_v5a1 import load_model  # noqa: E402
from src.validate import diff_ci, mean  # noqa: E402

DH_FIX = datetime(2026, 12, 19, 2, 0)     # 這之前建的 _dh 快取時間單位錯（2.19e-5 而非 1/44100），哼唱與音符錯位


def check_cache(eval_set):
    if eval_set != "dh440":
        return
    for c in CACHE.glob("TEST_pyin_dh*.pkl"):
        if datetime.fromtimestamp(c.stat().st_mtime) < DH_FIX:
            print(f"警告：{c} 建於 {datetime.fromtimestamp(c.stat().st_mtime):%Y-%m-%d %H:%M}，早於時間單位修正，"
                  "哼唱與音符錯位，結果不可用。先重建：\n"
                  "  python dataloader/hum_data_v5a1.py --build --align dh --splits TRAIN TEST --jobs 16")


@torch.no_grad()
def window_nll(model, loader, device, hum_on):
    """每個視窗的 (Σ −log p, 格數) 與 (猜中格數, 格數)，順序和 loader.dataset.items 相同（loader 不洗牌）。"""
    rows, accs = [], []
    for batch in loader:
        x, mask, chord, hum = (batch[k].to(device, non_blocking=True) for k in ("x", "mask", "chord", "hum"))
        target = batch["target"].to(device)
        B = x.size(0)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(x, mask, chord, hum, torch.zeros(B, dtype=torch.bool, device=device),
                           torch.full((B,), hum_on, device=device), select=mask)
        tgt = target[..., MEL][mask]
        ce = F.cross_entropy(logits[MEL].float(), tgt, reduction="none")
        b = mask.nonzero()[:, 0]                       # select=mask 的輸出順序 = mask.nonzero() 的順序
        num = torch.zeros(B, device=device).index_add_(0, b, ce)
        den = mask.sum(1).float()
        hit = torch.zeros(B, device=device).index_add_(0, b, (logits[MEL].argmax(-1) == tgt).float())
        rows.append(torch.stack([num, den], 1).cpu())
        accs.append(torch.stack([hit, den], 1).cpu())
    return torch.cat(rows).numpy().astype(np.float64), torch.cat(accs).numpy().astype(np.float64)


def evaluate(model, records, args, front, bars, device):
    loader = make_humtrans_loader(records, False, args.batch_size, args.workers, n_bars=bars,
                                  seed=args.seed, front=front)
    ds = loader.dataset
    songs = [music_id(records[r]["name"]) for r, _, _ in ds.items]
    mlen = np.array([spans[0][1] for _, _, spans in ds.items])
    (hum, acc_h), (nohum, acc_n) = window_nll(model, loader, device, True), window_nll(model, loader, device, False)
    out = {"windows": len(ds), "recordings": len(records), "songs": len(set(songs)),
           "hum": mean(hum), "nohum": mean(nohum),
           "gain": diff_ci(nohum, songs, hum, songs, n_boot=args.n_boot),
           "acc_hum": mean(acc_h), "acc_nohum": mean(acc_n),          # 遮罩格旋律 token 的 argmax 準確率（含 HOLD／REST）
           "acc_gain": diff_ci(acc_h, songs, acc_n, songs, n_boot=args.n_boot)}
    for m in sorted(set(mlen.tolist())):
        sel = mlen == m
        s = [songs[i] for i in np.flatnonzero(sel)]
        out[f"mask{m}"] = {"windows": int(sel.sum()), "hum": mean(hum[sel]), "nohum": mean(nohum[sel]),
                           "acc_hum": mean(acc_h[sel]), "acc_nohum": mean(acc_n[sel]),
                           "gain": diff_ci(nohum[sel], s, hum[sel], s, n_boot=args.n_boot)}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", type=Path, nargs="+", help="run 資料夾（讀 best.pt）或 .pt")
    p.add_argument("--set", dest="eval_set", choices=["dh440", "test", "valid"], default="dh440",
                   help="dh440 = Dynamic HumTrans 修正過的 TEST 440 段（v5A1 預設）；test = 官方 TEST 769 段（原始對齊）；"
                        "valid = 官方 VALID")
    p.add_argument("--hum-src", choices=[*HUM_SRCS, "both"],
                   help="真人哼唱來源；預設沿用各 checkpoint 訓練時的設定，both = 兩種都算")
    p.add_argument("--real-bars", type=int, help="視窗小節數；預設沿用 checkpoint 的 --real-bars（通常 8）")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0, help="固定遮罩的種子；和訓練相同（0）才能對上 log 的數字")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--out", type=Path, help="結果 JSON，預設 runs/eval_real_nll_v5a1/<set>.json")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    check_cache(args.eval_set)
    base = (load_records("VALID") if args.eval_set == "valid" else
            load_records("TEST", align="dh" if args.eval_set == "dh440" else "orig"))
    # 排除和誤差庫同曲的錄音：誤差庫都取自 TRAIN（A0-full 全部；A0／A1 是 TRAIN 的子集），用整個 TRAIN 排除較保守
    base, n_excl = exclude_songs(base, load_records("TRAIN"))
    print(f"評估集 {args.eval_set}：{len(base)} 段（排除與 TRAIN 同曲 {n_excl} 段）；裝置 {device}")

    results = {}
    for ckpt in args.checkpoints:
        model, ck = load_model(ckpt, device)
        front = ck.get("front", "id")
        trained = ck.get("hum_src", "pyin")
        srcs = list(HUM_SRCS) if args.hum_src == "both" else [args.hum_src or trained]
        bars = args.real_bars or int(ck.get("train_args", {}).get("real_bars", 8))
        name = Path(ckpt).name if Path(ckpt).is_dir() else f"{Path(ckpt).parent.name}/{Path(ckpt).name}"
        for src in srcs:
            r = evaluate(model, as_hum_src(base, src), args, front, bars, device)
            r.update({"checkpoint": str(ckpt), "hum_src": src, "trained_hum_src": trained, "front": front,
                      "real_bars": bars, "version": ck.get("version"), "epoch": ck.get("epoch")})
            results[f"{name} | hum={src}"] = r
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"\n  {'模型 | 哼唱來源':72s}{'NLL有':>8s}{'NLL無':>8s}{'gain':>9s}  95% CI（曲目 bootstrap）"
          f"{'acc有':>9s}{'acc無':>8s}")
    for key, r in results.items():
        g = r["gain"]
        print(f"  {key:72s}{r['hum']:8.3f}{r['nohum']:8.3f}{g['diff']:+9.3f}  [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]"
              f"{r['acc_hum']:9.3f}{r['acc_nohum']:8.3f}")
        for m in (k for k in r if k.startswith("mask")):
            s = r[m]
            print(f"  {'    遮罩 ' + m[4:] + ' 小節（' + str(s['windows']) + ' 視窗）':68s}"
                  f"{s['hum']:8.3f}{s['nohum']:8.3f}{s['gain']['diff']:+9.3f}"
                  f"  [{s['gain']['ci95'][0]:+.3f}, {s['gain']['ci95'][1]:+.3f}]{s['acc_hum']:9.3f}{s['acc_nohum']:8.3f}")
    n = next(iter(results.values()))
    print(f"\n（{n['windows']} 個視窗、{n['songs']} 首 HumTrans 曲目；只算旋律、和弦關掉；gain > 0 = 真人哼唱有幫助；acc = argmax 旋律 token 準確率，含 HOLD／REST）")

    out = args.out or ROOT / "runs" / "eval_real_nll_v5a1" / f"{args.eval_set}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"set": args.eval_set, "excluded_same_song": n_excl, "seed": args.seed,
                               "results": results}, indent=2, ensure_ascii=False, default=float))
    print(f"結果寫在 {out}")


if __name__ == "__main__":
    main()
