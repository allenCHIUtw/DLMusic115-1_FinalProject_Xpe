"""【V5A4】純量的調法（式 49）：在 HumTrans TRAIN × POP909_CL 訓練歌的主任務上選推論參數 ϑ。

    ϑ = (s_c^mel, s_h, κ0, κ1, T_mel, λ)，再接著選伴奏溫度 T_acc（s_c 的伴奏部分照設計稿固定 1）
資料：B = HumTrans TRAIN 的真人哼唱，排除和 VALID、TEST 同曲者；A = POP909_CL train 的視窗（固定遮罩）。
      完全不碰驗證與測試的曲目。
目標（這裡的定義，設計稿沒有寫明）
    旋律  J_mel = follow_noteF1 − μ·max(0, |dctr_melody| − τ)     （預設 μ = 5、τ = 0.03：和弦音比例的門檻）
    伴奏  J_acc = −(|dctr_bass| + |dctr_harm|)
做法：先跑 ϑ0（= V5A3 推論），再隨機搜尋 --trials 組；最好的 ϑ̂ 再掃 T_acc。
選好之後，CI95[A(ϑ̂) − A(ϑ0)] 請在驗證集上算（輸出最後會印出指令）：
    python src/eval_main_v5a4.py <run> --also-v5a3 <ϑ̂ 的參數>       # 「V5A4 推論 − V5A3 推論」的配對差，以歌 bootstrap

    python src/tune_v5a4.py runs/v5a3-a2_cl_token_s0 --pairs 512 --trials 40
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_data_v5a4 import load_fine, load_records, music_id  # noqa: E402
from dataloader.hum_draft_v5a4 import W_ALIGNED  # noqa: E402
from Models.hum_chord_transformer_v5a4 import load_model  # noqa: E402
from src.eval_main_v5a4 import build_pairs, run, score_pair  # noqa: E402
from src.eval_v5a4 import hum_sequence  # noqa: E402
from src.generate_v5a4 import DecodeCfg  # noqa: E402
from src.validate import mean  # noqa: E402

KEYS = ("follow_noteF1", "follow_rel", "follow_onF", "dctr_melody", "dctr_bass", "dctr_harm", "jump")


def tuning_records():
    ban = {music_id(r["name"]) for r in load_fine("VALID")} | {music_id(r["name"]) for r in load_records("TEST")}
    recs = [r for r in load_fine("TRAIN") if music_id(r["name"]) not in ban]
    return recs, len(ban)


def sample(rng):
    return {"s_c_mel": float(rng.choice([0.0, 0.25, 0.5, 0.75, 1.0])), "s_h": float(rng.choice([1.0, 1.0, 1.25, 1.5])),
            "kappa0": float(np.round(rng.uniform(0, 3), 2)), "kappa1": float(rng.choice([0.0, np.round(rng.uniform(0, 2), 2)])),
            "t_mel": float(rng.choice([0.1, 0.2, 0.3, 0.5])), "lam": 0.0}  # λ 固定 0：diag oracle 顯示 λ=1 讓 k* 選對率 46.9%→25.0%，而 J 對整段移調不敏感、選不出 λ


def to_cfg(th, t_acc, weights, rounds):
    return DecodeCfg(temps=(th["t_mel"], t_acc, t_acc, t_acc), s_c=(th["s_c_mel"], 1.0, 1.0, 1.0), s_h=th["s_h"],
                     kappa0=th["kappa0"], kappa1=th["kappa1"], lam=th["lam"], k_weights=tuple(weights), rounds=rounds)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--pairs", type=int, default=512, help="調參用幾對（固定種子抽樣）")
    p.add_argument("--trials", type=int, default=40)
    p.add_argument("--mu", type=float, default=5.0)
    p.add_argument("--tau", type=float, default=0.03)
    p.add_argument("--t-acc", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5])
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--mask-bars", type=int, nargs="+", default=[2, 4])
    p.add_argument("--max-stretch", type=float, default=1.25)
    p.add_argument("--warp-fit", type=Path)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(a.checkpoint, device)
    K, path, weights = model.hum_k, ck.get("chord_path", "bar"), ck.get("weights", W_ALIGNED)
    recs, n_ban = tuning_records()
    ns = SimpleNamespace(warp_fit=a.warp_fit, mask_bars=a.mask_bars, seed=a.seed, max_stretch=a.max_stretch, limit=None,
                         batch_size=a.batch_size)
    pairs, songs = build_pairs(ns, {K}, {path}, weights, False, hum_recs=recs, a_split="train", limit=a.pairs)
    print(f"調參資料：{len(pairs)} 對（B：{len(set(songs))} 首 HumTrans TRAIN，已排除 VALID／TEST 的 {n_ban} 首；"
          f"A：{len({q['ref']['a_song'] for q in pairs})} 首 POP909_CL train）", flush=True)
    hum_seqs = [hum_sequence(q[K, path]["hum"][:int(q["ref"]["mask"].sum()) * K]) for q in pairs]

    def evaluate(cfg):
        gens, _ = run(model, pairs, (K, path), cfg, True, device, ns)
        sc = [score_pair(g, q["ref"], h)[0] for g, q, h in zip(gens, pairs, hum_seqs)]
        return {k: mean(np.array([x[k] for x in sc], float)) for k in KEYS}

    j_mel = lambda r: r["follow_noteF1"] - a.mu * max(0.0, abs(r["dctr_melody"]) - a.tau)
    j_acc = lambda r: -(abs(r["dctr_bass"]) + abs(r["dctr_harm"]))
    rng = np.random.default_rng(a.seed)
    theta0 = {"s_c_mel": 1.0, "s_h": 1.0, "kappa0": 0.0, "kappa1": 0.0, "t_mel": 0.2, "lam": 0.0}
    trials = []
    for i in range(a.trials + 1):
        th = theta0 if i == 0 else sample(rng)
        t0 = time.time()
        r = evaluate(to_cfg(th, 0.2, weights, a.rounds))
        trials.append({"theta": th, "J_mel": j_mel(r), **r})
        print(f"  {i:3d} {'ϑ0（V5A3）' if i == 0 else '':10s} J {trials[-1]['J_mel']:.3f}  noteF1 {r['follow_noteF1']:.3f}  "
              f"dctr_mel {r['dctr_melody']:+.3f}  " + " ".join(f"{k}={v:g}" for k, v in th.items()) + f"  {time.time() - t0:.0f}s", flush=True)
    best = max(trials, key=lambda t: t["J_mel"])
    acc = []
    for t in a.t_acc:
        r = evaluate(to_cfg(best["theta"], t, weights, a.rounds))
        acc.append({"t_acc": t, "J_acc": j_acc(r), **r})
        print(f"  T_acc {t:g}：J_acc {acc[-1]['J_acc']:.3f}  dctr_bass {r['dctr_bass']:+.3f}  dctr_harm {r['dctr_harm']:+.3f}", flush=True)
    best_acc = max(acc, key=lambda t: t["J_acc"])
    th = best["theta"]
    cmd = (f"python src/eval_main_v5a4.py {a.checkpoint} --also-v5a3 --s-c-mel {th['s_c_mel']:g} --s-h {th['s_h']:g} "
           f"--kappa0 {th['kappa0']:g} --kappa1 {th['kappa1']:g} --lam {th['lam']:g} "
           f"--temps {th['t_mel']:g} {best_acc['t_acc']:g} {best_acc['t_acc']:g} {best_acc['t_acc']:g}")
    out = a.out or ROOT / "runs" / "eval_v5a4" / f"tune_{a.checkpoint.name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "pairs": len(pairs),
                                                 "objective": f"J_mel = noteF1 − {a.mu}·max(0, |dctr_mel| − {a.tau})；J_acc = −(|dctr_bass| + |dctr_harm|)",
                                                 "theta0": trials[0], "best": best, "best_t_acc": best_acc, "trials": trials,
                                                 "t_acc_scan": acc, "validate_cmd": cmd}, indent=1, ensure_ascii=False))
    print(f"\nϑ0 J {trials[0]['J_mel']:.3f} → ϑ̂ J {best['J_mel']:.3f}（noteF1 {best['follow_noteF1']:.3f}，dctr_mel {best['dctr_melody']:+.3f}）；"
          f"T_acc = {best_acc['t_acc']:g}\n寫入 {out}/result.json\n在驗證集上確認（以歌 bootstrap）：\n  {cmd}")


if __name__ == "__main__":
    main()
