"""【V5A2】訓練：只用 POP909 偽哼唱；輸入是自由速度變形後的哼唱，答案是拍子上的原 B 段（文件第 10 節）。

--stage 一次設好一組開關，對應文件 10.8 的實驗（F2、F3、F4 要分開訓練，才能分辨進步來自資料還是架構）：

    stage   哼唱對齊            每格小段 K   時間偏好   音高照抄   遮罩小節   前後文 dropout   loss 平均
    F0      逐格對齊（= V5A1）   1           ✗          ✗         2, 4       0               每格
    F2      自由變形＋頭尾對齊    1           ✗          ✗         2, 4       0               每格
    F3      同上                4           ✓          ✗         2, 4       0               每格
    F4      同上                4           ✓          ✓         2, 4       0               每格
    full    同上                4           ✓          ✓         1–8        0.15            每個視窗

單獨的開關（--hum-k、--time-bias／--no-time-bias、--copy／--no-copy、--mask-bars …）會覆寫 stage 的設定。

    T=runs/hum_fit_v3/fit.json
    python src/train_v5a2.py --stage F2 --theta $T --aug
    python src/train_v5a2.py --stage F4 --theta $T --aug --seed 1
    python src/train_v5a2.py --stage F4 --theta $T --aug --sigma-max 1        # 3a：降低音高雜訊
    python src/train_v5a2.py --stage F4 --max-steps 20 --limit-val 64 --name _smoke_v5a2   # 煙霧測試

選模型（best.pt）只看 POP909 val 的自由哼唱 CE；另外記錄逐格對齊的 val CE 與 HumTrans VALID 的旋律 NLL，不影響選模型。
輸出 runs/<名稱>/：best.pt、last.pt、history.json、curves.png（matplotlib，每個 epoch 更新）、TensorBoard。
⚠ 變形參數目前是暫定的掃描值（hum_warp_v5a2.WarpParams）；有 F5 錄音後改用 --warp-fit。
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_data_v5a2 import (FINE_CACHE, R_FINE, ErrorBank, exclude_songs, load_fine, load_records,  # noqa: E402
                                      make_humtrans_loader)
from dataloader.hum_degrade_v5a2 import load_theta  # noqa: E402
from dataloader.hum_draft_v5a2 import W_ALIGNED  # noqa: E402
from dataloader.hum_warp_v5a2 import WarpParams  # noqa: E402
from dataloader.POPloader import save_atomic  # noqa: E402
from dataloader.POPloader_v5a2 import DATA_ROOT, MEL, STREAMS, make_pop_loader  # noqa: E402
from Models.hum_chord_transformer_v5a2 import HumChordTransformer, ce_loss, load_model  # noqa: E402
from Models.style_loss_v5a2 import StyleFeatures, style_loss  # noqa: E402
from src.generate_v5a2 import setup_plt  # noqa: E402

SIZES = {"S": (256, 6, 8), "M": (256, 8, 8), "L": (512, 12, 8), "XL": (768, 12, 12)}   # (dim, layers, heads)
_F = dict(cond=None, hum_k=1, time_bias=False, copy=False, mask_bars=[2, 4], ctx_drop=0.0, loss_norm="cell")
STAGES = {"F0": {**_F, "cond": "aligned"}, "F2": _F, "F3": {**_F, "hum_k": 4, "time_bias": True},
          "F4": {**_F, "hum_k": 4, "time_bias": True, "copy": True},
          "full": {**_F, "hum_k": 4, "time_bias": True, "copy": True, "mask_bars": list(range(1, 9)),
                   "ctx_drop": 0.15, "loss_norm": "window"}}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    B = argparse.BooleanOptionalAction
    p.add_argument("--stage", choices=list(STAGES), default="F4")
    g = p.add_argument_group("覆寫 stage 的設定")
    g.add_argument("--cond", help="固定的哼唱條件，例如 aligned、free:0；不給 = 每筆抽 η ~ U(0, eta-max)")
    g.add_argument("--hum-k", type=int, help="每格切幾小段")
    g.add_argument("--time-bias", action=B, default=None, help="時間偏好 cross-attention")
    g.add_argument("--copy", action=B, default=None, help="音高照抄")
    g.add_argument("--mask-bars", type=int, nargs="+")
    g.add_argument("--ctx-drop", type=float, help="把遠處前後文換成 MASK 的機率")
    g.add_argument("--loss-norm", choices=["cell", "window"], help="window：長短遮罩權重相同")
    g = p.add_argument_group("哼唱")
    g.add_argument("--eta-max", type=float, default=1.0, help="變形強度上限（風險 R2：由弱到強掃描）")
    g.add_argument("--acc-drop", type=float, default=0.0, help="拿掉前後文伴奏與和弦、只留旋律的機率（實驗 B5）")
    g.add_argument("--p-aligned", type=float, default=0.0, help="訓練時改給逐格對齊哼唱的機率（實驗 B3）")
    g.add_argument("--warp-fit", type=Path, help="WarpParams 的 JSON；不給就用暫定值")
    g.add_argument("--max-stretch", type=float, default=0.0,
                   help="只用頭尾對齊不會拉長超過這個倍數的遮罩，例如 1.25；0 = 不過濾（train 與 val 都套用）")
    g.add_argument("--sigma-max", type=float, default=2.0, help="音高退化強度上限；1 = 實驗 3a")
    g.add_argument("--theta", type=Path, help="參數化退化的 fit.json")
    g.add_argument("--bank-p", type=float, default=0.5, help="改用真人誤差移植的機率")
    g.add_argument("--k-wrong", type=float, default=0.1, help="故意給錯 k* 的機率（只影響 copy）")
    g = p.add_argument_group("模型與最佳化（預設同 V5A1）")
    g.add_argument("--chord", choices=["abs", "rel", "none"], default="rel")
    g.add_argument("--size", choices=list(SIZES), default="M")
    g.add_argument("--hum-layers", type=int, default=2)
    g.add_argument("--bar-pos", action="store_true")
    g.add_argument("--dropout", type=float, default=0.1)
    g.add_argument("--aug", action="store_true", help="MIDI 增強：移調 −5..+6、力度 ×U(0.8, 1.2)")
    g.add_argument("--reveal", choices=["none", "cos"], default="none", help="cos：MaskGIT 式訓練（實驗 3k）")
    g.add_argument("--r-s", type=float, default=0.1, help="風格 loss 相對 CE 的比例")
    g.add_argument("--beta", type=float, default=1.0)
    g.add_argument("--style-w", type=int, default=16)
    g.add_argument("--ema", type=float, default=0.99)
    g.add_argument("--cond-drop", type=float, default=0.15)
    g.add_argument("--epochs", type=int, default=80)
    g.add_argument("--patience", type=int, default=10)
    g.add_argument("--batch-size", type=int, default=64)
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--warmup", type=int, default=500)
    g.add_argument("--weight-decay", type=float, default=0.01)
    g.add_argument("--init", type=Path, help="從既有 checkpoint 的權重開始（可用 V5A1；新模組維持初始值）")
    g = p.add_argument_group("執行")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--workers", type=int, default=6)
    g.add_argument("--data-root", type=Path, default=DATA_ROOT)
    g.add_argument("--out", type=Path, default=ROOT / "runs")
    g.add_argument("--name")
    g.add_argument("--resume", action="store_true")
    g.add_argument("--max-steps", type=int, help="煙霧測試用")
    g.add_argument("--limit-val", type=int, help="每個驗證集最多幾個視窗（煙霧測試用）")
    a = p.parse_args()
    a.override = [k for k, v in STAGES[a.stage].items() if getattr(a, k) is not None and getattr(a, k) != v]
    for k, v in STAGES[a.stage].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    return a


def run_name(a):
    """名稱只寫和預設不同的地方。"""
    s = f"v5a2_{a.stage}_{a.chord}_{a.size}"
    short = {"cond": f"_{a.cond}".replace(":", ""), "hum_k": f"_k{a.hum_k}", "time_bias": f"_tb{int(a.time_bias)}",
             "copy": f"_cp{int(a.copy)}", "mask_bars": "_m" + "-".join(map(str, a.mask_bars)),
             "ctx_drop": f"_cd{a.ctx_drop:g}", "loss_norm": f"_ln{a.loss_norm}"}
    s += "".join(short[k] for k in a.override)
    for key, dflt, tag in (("eta_max", 1.0, "eta"), ("p_aligned", 0.0, "pa"), ("acc_drop", 0.0, "ad"), ("sigma_max", 2.0, "sig"), ("max_stretch", 0.0, "ms"), ("bank_p", 0.5, "bank"),
                           ("k_wrong", 0.1, "kw"), ("r_s", 0.1, "rs"), ("hum_layers", 2, "h")):
        if getattr(a, key) != dflt:
            s += f"_{tag}{getattr(a, key):g}"
    s += "_bp" * a.bar_pos + "_rv" * (a.reveal != "none") + "_wfit" * bool(a.warp_fit) + "_init" * bool(a.init)
    return s + "_aug" * a.aug + "_thfit" * bool(a.theta) + f"_s{a.seed}"


def reveal_cells(x, target, mask, mode):
    """cos：每格以 γ = cos(πu/2) 的機率保持遮住，其餘換回原 token。回傳 (x', 仍遮住的格)；每筆至少留一格。"""
    if mode == "none":
        return x, mask
    gamma = torch.cos(math.pi / 2 * torch.rand(len(x), 1, device=x.device))
    still = mask & (torch.rand(mask.shape, device=x.device) < gamma)
    still |= mask & (mask.cumsum(1) == 1) & ~still.any(1, keepdim=True)
    return torch.where((mask & ~still)[..., None], target, x), still


def to_dev(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device, chord_on=True, hum_on=True, mel_only=False):
    """遮罩格平均的 NLL：ce（四聲部和）與各聲部。mel_only：HumTrans 的伴奏沒有答案，只算旋律。"""
    model.eval()
    tot, n = torch.zeros(4), 0
    for batch in loader:
        b = to_dev(batch, device)
        B = len(b["x"])
        on = lambda v: torch.full((B,), v, dtype=torch.bool, device=device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(b["x"], b["mask"], b["chord"], b["hum"], b["draft"], on(chord_on), on(hum_on), select=b["mask"])
        tgt = b["target"][b["mask"]]
        for k in ((MEL,) if mel_only else range(4)):
            tot[k] += torch.nn.functional.cross_entropy(logits[k].float(), tgt[:, k], reduction="sum").item()
        n += len(tgt)
    out = dict(zip(STREAMS, (tot / max(n, 1)).tolist()))
    out["ce"] = sum(out.values())
    return out


def plot_curves(hist, path, title):
    plt = setup_plt()
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    ax[0].plot(ep, [h["train_ce"] for h in hist], color="#888", label="訓練")
    ax[0].plot(ep, [h["val"]["ce"] for h in hist], color="#1f6fb4", label="驗證：自由哼唱（選模型用）")
    ax[0].plot(ep, [h["val_aligned"]["ce"] for h in hist], color="#1f6fb4", ls="--", label="驗證：逐格對齊")
    best = min(hist, key=lambda h: h["val"]["ce"])
    ax[0].axvline(best["epoch"], color="#c0392b", lw=1, ls=":")
    ax[0].set_title(f"總 CE（最佳 epoch {best['epoch']}：{best['val']['ce']:.3f}）")
    for s, c in zip(STREAMS, ("#c0392b", "#1f6fb4", "#2e8b57", "#888")):
        ax[1].plot(ep, [h["val"][s] for h in hist], color=c, label={"mel": "旋律", "bass": "低音", "harm": "和聲", "vel": "力度"}[s])
    ax[1].set_title("各聲部 NLL（自由哼唱）")
    ax[2].plot(ep, [h["val_nohum"]["mel"] - h["val"]["mel"] for h in hist], color="#1f6fb4", label="POP909 val，自由哼唱")
    if hist[-1].get("real"):
        ax[2].plot(ep, [h["real"]["gain"] for h in hist], color="#d98200", label="HumTrans VALID，頭尾對齊")
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set_title("哼唱帶來的旋律 gain（> 0 = 有用）")
    if hist[-1]["w"]:
        for i in range(len(hist[-1]["w"])):
            ax[3].plot(ep, [h["w"][i] for h in hist], color=plt.cm.viridis(i / max(1, len(hist[-1]["w"]) - 1)), lw=1)
        ax[3].set_title("時間容忍寬度 w（格；淺色 = 深層）")
    else:
        ax[3].plot(ep, [h["lr"] for h in hist], color="#888")
        ax[3].set_title("學習率")
    for a in ax:
        a.set_xlabel("epoch")
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    args = parse_args()
    name = args.name or run_name(args)
    run = args.out / name
    if run.exists() and not args.resume and args.max_steps is None:
        sys.exit(f"{run} 已存在；續跑請加 --resume，重訓請先移走它")
    for path in (args.theta, args.warp_fit, args.init):
        if path and not path.exists():
            sys.exit(f"找不到 {path}")
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    theta, warp = load_theta(args.theta), WarpParams.load(args.warp_fit)
    if not args.warp_fit and args.cond is None:
        print(f"⚠ 變形參數用暫定值 {warp.dict()}，不是從真人量到的（見 F5）")

    bank_recs = load_records("TRAIN")
    bank = ErrorBank(bank_recs)
    aug = None
    if args.aug:
        from dataloader.augment_v5a2 import MidiAugment, load_cache
        aug = MidiAugment(load_cache(args.data_root), (-5, 6), (0.8, 1.2), (), "retok")
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, root=args.data_root, theta=theta, K=args.hum_k,
              mask_bars=args.mask_bars, warp=warp, max_stretch=args.max_stretch)
    train_loader = make_pop_loader("train", sigma=(0.0, args.sigma_max), bank=bank, bank_p=args.bank_p, aug=aug,
                                   cond=args.cond, eta_max=args.eta_max, k_wrong=args.k_wrong, ctx_drop=args.ctx_drop,
                                   p_aligned=args.p_aligned, acc_drop=args.acc_drop, **kw)
    # 驗證集的設定固定（σ = 1、一半真人誤差、η ~ U(0,1)），不隨 --sigma-max、--eta-max 改變，各 run 才能比較
    vkw = {**kw, "num_workers": min(2, args.workers), "limit": args.limit_val}
    val_loader = make_pop_loader("val", sigma=1.0, bank=bank, bank_p=0.5, **vkw)
    val_aligned = make_pop_loader("val", sigma=1.0, bank=bank, bank_p=0.5, cond="aligned", **vkw)
    real_loader = None
    if (FINE_CACHE / f"VALID_pyin_r{R_FINE}.pkl").exists():
        recs, _ = exclude_songs(load_fine("VALID"), bank_recs)
        real_loader = make_humtrans_loader(recs, K=args.hum_k, cond="free:0", limit=args.limit_val)
    else:
        print("注意：沒有 HumTrans VALID 快取，略過真人監看（python dataloader/hum_data_v5a2.py --build）")

    dim, layers, heads = SIZES[args.size]
    model_args = {"chord": args.chord, "dim": dim, "layers": layers, "heads": heads, "dropout": args.dropout,
                  "hum_layers": args.hum_layers, "bar_pos": args.bar_pos, "hum_k": args.hum_k,
                  "time_bias": args.time_bias, "copy": args.copy, "mute_unvoiced": True}
    model = HumChordTransformer(**model_args).to(device)
    if args.init:
        miss, extra = model.load_state_dict(load_model(args.init, device)[0].state_dict(), strict=False)
        print(f"從 {args.init} 載入權重；保持初始值的參數：{miss or '無'}；沒用到的：{extra or '無'}")
    feat = StyleFeatures().to(device)
    params = list(model.parameters())
    print(f"{name} on {device}：{sum(p.numel() for p in params) / 1e6:.2f}M 參數；train {len(train_loader.dataset)}、"
          f"val {len(val_loader.dataset)} 個視窗；K={args.hum_k} 時間偏好={args.time_bias} 照抄={args.copy} "
          f"遮罩 {args.mask_bars} 小節；哼唱 {args.cond or f'free:U(0,{args.eta_max:g})'}")

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total = args.max_steps or args.epochs * len(train_loader)
    warmup = min(args.warmup, total // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warmup if s < warmup else
                                              0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total - warmup)))))
    state = {"epoch": 0, "step": 0, "best": float("inf"), "bad": 0, "ema": {}, "history": []}
    if args.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=device, weights_only=False)
        if ck["model_args"] != model_args:
            sys.exit("--resume 的模型設定和 last.pt 不同")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        print(f"從 epoch {state['epoch']} 續跑，目前最佳 {state['best']:.4f}")
    run.mkdir(parents=True, exist_ok=True)
    meta = {"model_args": model_args, "version": "V5A2", "stage": args.stage, "theta": theta, "warp": warp.dict(),
            "weights": list(W_ALIGNED), "mask_bars": list(args.mask_bars),
            "train_args": {k: str(v) for k, v in vars(args).items()}}

    writer, per_window = SummaryWriter(run), args.loss_norm == "window"
    while state["epoch"] < args.epochs and state["bad"] < args.patience:
        model.train()
        t0, sum_ce, sum_st, nb = time.time(), 0.0, 0.0, 0
        for batch in train_loader:
            b = to_dev(batch, device)
            x, target, mask, B = b["x"], b["target"], b["mask"], len(b["x"])
            chord_on = (torch.rand(B, device=device) >= args.cond_drop) & ~b["no_acc"]
            hum_on = torch.rand(B, device=device) >= args.cond_drop
            xin, still = reveal_cells(x, target, mask, args.reveal)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(xin, mask, b["chord"], b["hum"], b["draft"], chord_on, hum_on, select=mask)
            sub = still[mask]
            ce, _ = ce_loss([lg[sub] for lg in logits], target, still, per_window)
            ramp = min(1.0, max(0.0, (state["step"] / total - 0.15) / 0.25))            # 式 15 的 λ(τ)
            with torch.autocast(device, enabled=False), torch.set_grad_enabled(ramp > 0):
                st = style_loss(feat, logits, target, mask, args.style_w, args.beta)[0].mean()
            bar = state["ema"]
            for key, v in (("ce", ce.item()), ("style", st.item())):
                bar[key] = v if key not in bar else args.ema * bar[key] + (1 - args.ema) * v
            w_s = args.r_s * ramp * bar["ce"] / max(bar["style"], 1e-8)
            loss = ce + w_s * st if w_s > 0 else ce
            if not torch.isfinite(loss):
                sys.exit(f"loss 不是有限值（step {state['step']}，ce {ce.item()}，style {st.item()}），停止訓練")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            state["step"] += 1
            sum_ce, sum_st, nb = sum_ce + ce.item(), sum_st + st.item(), nb + 1
            if state["step"] % 100 == 0:
                writer.add_scalar("train/ce_step", ce.item(), state["step"])
                writer.add_scalar("weight/style", w_s, state["step"])
            if args.max_steps and state["step"] >= args.max_steps:
                break

        val, va = evaluate(model, val_loader, device), evaluate(model, val_aligned, device)
        vn = evaluate(model, val_loader, device, hum_on=False)
        real = None
        if real_loader:
            r1, r0 = (evaluate(model, real_loader, device, False, h, True)["mel"] for h in (True, False))
            real = {"hum": r1, "nohum": r0, "gain": r0 - r1}
        state["epoch"] += 1
        better = val["ce"] < state["best"]
        state["best"], state["bad"] = (val["ce"], 0) if better else (state["best"], state["bad"] + 1)
        ws = [math.exp(bk.log_w.item()) for bk in model.blocks] if args.time_bias else []
        h = {"epoch": state["epoch"], "train_ce": sum_ce / nb, "train_style": sum_st / nb, "val": val, "val_aligned": va,
             "val_nohum": vn, "real": real, "w": ws, "w_copy": math.exp(model.copy.log_w.item()) if args.copy else None,
             "lr": sched.get_last_lr()[0], "sec": time.time() - t0}
        state["history"].append(h)
        if better:
            save_atomic({"model": model.state_dict(), **meta, "epoch": h["epoch"], "val": val, "val_aligned": va,
                         "real": real}, run / "best.pt")
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "state": state,
                     **meta}, run / "last.pt")
        (run / "history.json").write_text(json.dumps(state["history"], indent=1))
        plot_curves(state["history"], run / "curves.png", name)
        for k, v in (("val/ce_free", val["ce"]), ("val/ce_aligned", va["ce"]), ("val/mel_free", val["mel"]),
                     ("val/mel_gain", vn["mel"] - val["mel"]), ("train/ce", h["train_ce"]), ("train/style", h["train_style"])):
            writer.add_scalar(k, v, h["epoch"])
        if real:
            writer.add_scalar("real/mel_gain", real["gain"], h["epoch"])
        print(f"epoch {h['epoch']:3d}  train {h['train_ce']:.4f}  val 自由 {val['ce']:.4f}（mel {val['mel']:.3f}，"
              f"gain {vn['mel'] - val['mel']:+.3f}） 對齊 {va['ce']:.4f}（mel {va['mel']:.3f}）"
              + (f"  真人 gain {real['gain']:+.3f}" if real else "") + f"{' *' if better else '  '} {h['sec']:.0f}s", flush=True)
        if args.max_steps and state["step"] >= args.max_steps:
            break
    writer.close()
    print(f"完成，最佳 val CE {state['best']:.4f} → {run / 'best.pt'}；曲線圖 {run / 'curves.png'}")


if __name__ == "__main__":
    main()
