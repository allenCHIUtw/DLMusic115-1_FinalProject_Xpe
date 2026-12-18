"""Hum2Edit v5 訓練（獨立於 v3／v3.5 的腳本；v3.5 的 (A) 誤差移植、(C) 真人哼唱樣本、v3_AH 的 MIDI 增強都保留）

v5 相對 v3.5／v3_AH 的改動（對應 v5 圖的式子）
    共用哼唱編碼器  --hum-layers 2（2–4 層雙向，偽哼唱與真人哼唱共用、無來源標籤，式 10）；--bar-pos 加小節內位置（式 5，選做）
    MIDI 增強       --aug 時預設在 MIDI 音符層移調後再格點化（--aug-mode retok，式 2）
    HumTrans 增強   --real-transpose -5 6：目標旋律與哼唱一起移調（式 3，選做）
    總損失（式 15） --balance ema：
        L = L_CE + r_s λ(τ) · sg[L̄_CE]/sg[L̄_s] · L_s + r_r · f_real · sg[L̄_CE]/sg[L̄_r] · L_r
        L̄ ← 0.99 L̄ + 0.01 L（--ema），λ(τ) = clip((τ − 0.15)/0.25, 0, 1)，f_real = 批次中 HumTrans 的占比
    MaskGIT 式訓練  --reveal cos（選做，圖上沒有）：遮罩區內每格以 γ = cos(πu/2) 的機率保持遮住，CE 只算仍遮住的格；
                    推論用 --rounds R（式 16）
    加 --balance fixed --hum-layers 0 --aug-mode token 可回到 v3.5／v3_AH 的設定（對照用）

驗證（每個 epoch）
    POP909 val，g(θ, σ=1) 哼唱     → val L_CE（選 best.pt 用這個，和 v3／v3.5 可比）
    POP909 val，誤差移植哼唱        → 只記錄
    HumTrans VALID 真人哼唱         → 旋律 NLL（有／無哼唱）與差值 ΔNLL_mel^real

    python dataloader/hum_data_v5.py --build --jobs 16      # HumTrans 快取（TRAIN、VALID；預設與 v3.5 共用，已有就不用跑）
    python dataloader/augment_v5.py --build                 # v5 自己的 MIDI 增強快取（~/.cache/pop909_infilling/aug_v5_*.pkl）
    T=runs/hum_fit_v3/fit.json
    python src/train_v5.py --chord rel --theta $T --aug                    # v5 主模型
    python src/train_v5.py --chord rel --theta $T --aug --reveal cos       # 加 MaskGIT 式訓練
    python src/train_v5.py --chord rel --theta $T --aug --r-r 0            # 只有誤差移植（A）
    python src/train_v5.py --chord rel --theta $T --aug --bank-p 0         # 只有真人樣本（C）
    python src/train_v5.py --chord abs --theta $T --aug                    # 絕對和弦編碼（H1、H3、H5）

輸出在 runs/<名稱>/：best.pt、last.pt、TensorBoard；名稱見 main()（以 v5_ 開頭）。
checkpoint 給 src/validate_v5.py、src/real_hum_v5.py、src/demo_v5.py、src/demo_simple_v5.py 用。
"""
import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_degrade_v3 import load_theta  # noqa: E402
from dataloader.hum_data_v5 import ErrorBank, load_records, make_humtrans_loader, make_pop_loader  # noqa: E402
from dataloader.POPloader import save_atomic  # noqa: E402
from dataloader.POPloader_v3 import DATA_ROOT, MEL, STREAMS  # noqa: E402
from Models.hum_chord_transformer_v5 import HumChordTransformer, ce_loss  # noqa: E402
from Models.style_loss_v3 import StyleFeatures, style_loss  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chord", choices=["abs", "rel", "none"], default="rel")
    p.add_argument("--bank-p", type=float, default=0.5, help="(A) POP909 哼唱改用真實誤差移植的機率；0 = 關")
    p.add_argument("--real-w", type=float, default=0.5, help="(C) HumTrans 真人哼唱旋律 CE 的權重 μ；0 = 關")
    p.add_argument("--real-batch", type=int, default=32, help="(C) 每步的 HumTrans 批次大小")
    p.add_argument("--real-bars", type=int, default=8, help="(C) HumTrans 視窗小節數")
    p.add_argument("--humtrans-train", type=Path, help="HumTrans TRAIN 快取（預設取最大的）")
    p.add_argument("--humtrans-valid", type=Path, help="HumTrans VALID 快取（預設取最大的）")
    p.add_argument("--aug", action="store_true", help="v3_AH：等於 --transpose -5 6 --vel-scale 0.8 1.2")
    p.add_argument("--transpose", type=int, nargs=2, metavar=("LO", "HI"), help="移調範圍（半音，含兩端）")
    p.add_argument("--vel-scale", type=float, nargs=2, metavar=("LO", "HI"), help="力度縮放 s ~ U(LO, HI)")
    p.add_argument("--aug-mode", choices=["token", "retok"], default="retok",
                   help="retok（v5 預設）：在 MIDI 音符層移調後重新格點化；token：聲部在 k=0 切好後整體移調")
    p.add_argument("--aug-range", type=int, nargs=2, default=[0, 127], metavar=("LO", "HI"),
                   help="式 (2) 的 K(x)：移調後 mel、bass 起音要落在這個 MIDI 音高範圍內")
    p.add_argument("--aug-into-holdout", action="store_true",
                   help="圖 v3_AH (D)：允許移調進 --holdout-keys，H2 改看 Δ_int；預設不允許")
    p.add_argument("--balance", choices=["ema", "fixed"], default="ema",
                   help="ema：v5 式 15 的比例歸一；fixed：v3.5 的 L_CE + λ L_s + μ L_r（用 --lam-max、--real-w）")
    p.add_argument("--r-s", type=float, default=0.1, help="ema：風格 loss 相對 CE 的比例 r_s")
    p.add_argument("--r-r", type=float, default=0.4, help="ema：真人哼唱 loss 相對 CE 的比例 r_r；0 = 不用真人樣本")
    p.add_argument("--ema", type=float, default=0.99, help="ema：L̄ 的衰減")
    p.add_argument("--hum-layers", type=int, default=2, help="共用哼唱編碼器的雙向層數（v5 用 2–4；0 = v3）")
    p.add_argument("--bar-pos", action="store_true", help="加小節內位置嵌入 P^bar_{t mod 16}（式 5，選做）")
    p.add_argument("--real-transpose", type=int, nargs=2, default=[0, 0], metavar=("LO", "HI"),
                   help="HumTrans 增強：目標旋律與哼唱一起移調（式 3，選做），例如 -5 6")
    p.add_argument("--reveal", choices=["none", "cos"], default="none",
                   help="cos：MaskGIT 式訓練，遮罩區內隨機換回一部分原 token（配合推論 --rounds）")
    p.add_argument("--lam-max", type=float, default=0.5)
    p.add_argument("--lam-start", type=float, default=0.15)
    p.add_argument("--lam-end", type=float, default=0.4)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--style-w", type=int, default=16)
    p.add_argument("--cond-drop", type=float, default=0.15)
    p.add_argument("--sigma-max", type=float, default=2.0)
    p.add_argument("--theta", type=Path)
    p.add_argument("--holdout-keys", type=int, nargs="*", default=[])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--no-gate", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    p.add_argument("--name")
    p.add_argument("--max-steps", type=int, help="煙霧測試用")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


# 從 src/train_v3.py 複製，v5 獨立維護
def evaluate(model, feat, loader, device, style_w, beta, chord_on=True, hum_on=True):
    """val 上的 L_CE（遮罩格平均，四個 stream 相加）、各 stream NLL、L_style。"""
    model.eval()
    tot = {"ce": 0.0, "style": 0.0, **{s: 0.0 for s in STREAMS}}
    n_tok = n_win = 0
    for batch in loader:
        x, target, mask, chord, hum = (batch[k].to(device) for k in ("x", "target", "mask", "chord", "hum"))
        B = x.size(0)
        flags = dict(chord_on=torch.full((B,), chord_on, device=device), hum_on=torch.full((B,), hum_on, device=device))
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(x, mask, chord, hum, select=mask, **flags)
        ce, parts = ce_loss(logits, target, mask)
        st, _, _ = style_loss(feat, logits, target, mask, style_w, beta)
        n = int(mask.sum())
        tot["ce"] += ce.item() * n
        for s, v in zip(STREAMS, parts.tolist()):
            tot[s] += v * n
        tot["style"] += st.sum().item()
        n_tok += n
        n_win += B
    out = {k: v / n_tok for k, v in tot.items() if k != "style"}
    out["style"] = tot["style"] / n_win
    return out


def reveal_cells(x, target, mask, mode):
    """MaskGIT 式訓練：遮罩區內每格以 γ = cos(πu/2) 的機率保持遮住（每筆一個 u），其餘換回原 token。

    回傳 (x', still)：still ⊆ mask 是仍遮住、要算 loss 的格；每筆至少留一格。mode="none" 時原樣回傳。
    傳給模型的 mask 仍是整個 M（和弦、哼唱都依 M 對齊），只有 x 裡的 MASK 變少。
    """
    if mode == "none":
        return x, mask
    B = x.size(0)
    gamma = torch.cos(math.pi / 2 * torch.rand(B, 1, device=x.device))
    still = mask & (torch.rand(mask.shape, device=x.device) < gamma)
    first = mask & (mask.cumsum(1) == 1)
    still |= first & ~still.any(1, keepdim=True)
    return torch.where((mask & ~still)[..., None], target, x), still


def mel_ce(model, batch, device, hum_on=True, reveal="none"):
    """HumTrans 批次：遮罩格的旋律 −log p 平均（和弦關掉）。回傳 (loss, 格數)。"""
    x, target, mask, chord, hum = (batch[k].to(device, non_blocking=True)
                                   for k in ("x", "target", "mask", "chord", "hum"))
    B = x.size(0)
    x, still = reveal_cells(x, target, mask, reveal)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        logits = model(x, mask, chord, hum, torch.zeros(B, dtype=torch.bool, device=device),
                       torch.full((B,), hum_on, device=device), select=still)
    return F.cross_entropy(logits[MEL].float(), target[..., MEL][still]), int(still.sum())


@torch.no_grad()
def evaluate_real(model, loader, device):
    """HumTrans VALID：旋律 NLL（有／無真人哼唱）。"""
    model.eval()
    out = {}
    for hum_on in (True, False):
        tot = n = 0
        for batch in loader:
            l, k = mel_ce(model, batch, device, hum_on)
            tot += l.item() * k
            n += k
        out["hum" if hum_on else "nohum"] = tot / max(n, 1)
    out["gain"] = out["nohum"] - out["hum"]
    return out


def main():
    args = parse_args()
    args.holdout_keys = sorted(set(args.holdout_keys))
    if args.aug:
        args.transpose = args.transpose or [-5, 6]
        args.vel_scale = args.vel_scale or [0.8, 1.2]
    args.transpose = args.transpose or [0, 0]
    args.vel_scale = args.vel_scale or [1.0, 1.0]
    use_aug = args.transpose != [0, 0] or args.vel_scale != [1.0, 1.0]
    ema = args.balance == "ema"
    use_real = (args.r_r if ema else args.real_w) > 0
    if ema:
        name = args.name or (f"v5_{args.chord}_h{args.hum_layers}{'_bp' if args.bar_pos else ''}_rs{args.r_s:g}"
                             f"_rr{args.r_r:g}_bank{args.bank_p:g}"
                             f"{'_rv' if args.reveal != 'none' else ''}"
                             f"{'_rt' if args.real_transpose != [0, 0] else ''}_s{args.seed}")
    else:
        name = args.name or f"v35_{args.chord}_lam{args.lam_max:g}_bank{args.bank_p:g}_real{args.real_w:g}_s{args.seed}"
    if use_aug and not args.name:
        name += ("_tok" if args.aug_mode == "token" else "") if ema else ("_retok" if args.aug_mode == "retok" else "")
        name += "_aug" if (args.transpose, args.vel_scale) == ([-5, 6], [0.8, 1.2]) else (
            f"_tr{args.transpose[0]}..{args.transpose[1]}_vs{args.vel_scale[0]:g}-{args.vel_scale[1]:g}")
    if args.theta and not args.name:
        name += "_thfit"
    if args.holdout_keys and not args.name:
        name += "_hold" + "-".join(map(str, args.holdout_keys))
        if use_aug and args.aug_into_holdout:
            name += "_into"
    if args.theta and not args.theta.exists():
        sys.exit(f"找不到 {args.theta}：先跑 python analysis/fit_degrade_v3.py")
    theta = load_theta(args.theta)
    run = args.out / name
    if run.exists() and not args.resume and args.max_steps is None:
        sys.exit(f"{run} 已存在；續跑請加 --resume，重訓請先移走它")
    run.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ht_train = load_records("TRAIN", path=args.humtrans_train)
    ht_valid = load_records("VALID", path=args.humtrans_valid)
    bank = ErrorBank(ht_train) if args.bank_p > 0 else None
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, root=args.data_root,
              holdout_keys=args.holdout_keys, theta=theta)
    aug = None
    if use_aug:
        from dataloader.augment_v5 import MidiAugment, load_cache
        aug = MidiAugment(load_cache(args.data_root), args.transpose, args.vel_scale, args.holdout_keys,
                          args.aug_mode, args.aug_range, args.aug_into_holdout)
    train_loader = make_pop_loader("train", bank=bank, bank_p=args.bank_p, aug=aug,
                                   sigma=(0.0, args.sigma_max), **kw)                # val／test 不增強
    val_loader = make_pop_loader("val", sigma=1.0, **kw)                       # 和 v3 相同：選模型用
    val_bank = make_pop_loader("val", bank=ErrorBank(ht_train), bank_p=1.0, sigma=1.0, **kw)
    real_train = (make_humtrans_loader(ht_train, True, args.real_batch, 2, n_bars=args.real_bars, seed=args.seed,
                                       transpose=args.real_transpose)
                  if use_real else None)
    f_real = args.real_batch / (args.batch_size + args.real_batch)            # 式 15：批次中 HumTrans 的占比
    real_val = make_humtrans_loader(ht_valid, False, 64, 2, n_bars=args.real_bars, seed=args.seed)
    print(f"{name} on {device}: POP train {len(train_loader.dataset)} / val {len(val_loader.dataset)} windows；"
          f"HumTrans TRAIN {len(ht_train)} 段（誤差庫 {len(bank) if bank else 0} 段"
          f"{f'，真人樣本 {len(real_train.dataset)} 個視窗' if real_train else ''}），VALID {len(real_val.dataset)} 個視窗"
          f"{f'；MIDI aug 移調 {args.transpose} 力度 ×U{tuple(args.vel_scale)}' if aug else ''}")

    model_args = {"chord": args.chord, "dim": args.dim, "layers": args.layers, "heads": args.heads,
                  "dropout": args.dropout, "gate": not args.no_gate,
                  "hum_layers": args.hum_layers, "bar_pos": args.bar_pos}
    model = HumChordTransformer(**model_args).to(device)
    feat = StyleFeatures().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"參數 {sum(p.numel() for p in params) / 1e6:.2f}M")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total = args.max_steps or args.epochs * len(train_loader)
    warmup = min(args.warmup, total // 10 + 1)

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))

    def lam(step):
        """fixed：λ_max · clip(·)；ema：式 15 的 λ(τ) = clip((τ − 0.15)/0.25, 0, 1)（比例由 r_s 決定）。"""
        a, b = args.lam_start * total, args.lam_end * total
        ramp = min(1.0, max(0.0, (step - a) / max(1.0, b - a)))
        return ramp if ema else args.lam_max * ramp

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    state = {"epoch": 0, "step": 0, "best": float("inf"), "bad": 0, "ema": {}}
    if args.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        state.setdefault("ema", {})
        print(f"從 epoch {state['epoch']} 續跑，目前最佳 val L_CE {state['best']:.4f}")

    meta = {"model_args": model_args, "theta": theta, "sigma_max": args.sigma_max,
            "holdout_keys": args.holdout_keys, "version": "v5" if ema else ("v3_AH" if aug else "v3.5"),
            "aug": {"transpose": args.transpose, "vel_scale": args.vel_scale, "mode": args.aug_mode,
                    "range": args.aug_range, "into_holdout": args.aug_into_holdout} if aug else None,
            "train_args": {k: str(v) for k, v in vars(args).items()}}

    def real_batches():
        while True:
            yield from real_train

    real_iter = real_batches() if real_train else None
    writer = SummaryWriter(run)
    while state["epoch"] < args.epochs and state["bad"] < args.patience:
        model.train()
        t0, run_ce, run_st, run_real, nb = time.time(), 0.0, 0.0, 0.0, 0
        for batch in train_loader:
            x, target, mask, chord, hum = (batch[k].to(device, non_blocking=True)
                                           for k in ("x", "target", "mask", "chord", "hum"))
            B = x.size(0)
            chord_on = torch.rand(B, device=device) >= args.cond_drop
            hum_on = torch.rand(B, device=device) >= args.cond_drop
            xin, still = reveal_cells(x, target, mask, args.reveal)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(xin, mask, chord, hum, chord_on, hum_on, select=mask)
            sub = still[mask]
            ce, _ = ce_loss([lg[sub] for lg in logits], target, still)
            lam_now = lam(state["step"])
            with torch.autocast(device, enabled=False), torch.set_grad_enabled(lam_now > 0):
                st = style_loss(feat, logits, target, mask, args.style_w, args.beta)[0].mean()
            real = None
            if real_iter is not None:
                real, _ = mel_ce(model, next(real_iter), device, reveal=args.reveal)
                run_real += real.item()
            if ema:                         # 式 15：L̄ ← d L̄ + (1−d) L，權重 r_i · sg[L̄_CE] / sg[L̄_i]
                bar = state["ema"]
                for key, v in (("ce", ce), ("style", st), ("real", real)):
                    if v is not None:
                        v = float(v.detach())
                        bar[key] = v if key not in bar else args.ema * bar[key] + (1 - args.ema) * v
                w_s = args.r_s * lam_now * bar["ce"] / max(bar["style"], 1e-8)
                w_r = args.r_r * f_real * bar["ce"] / max(bar["real"], 1e-8) if real is not None else 0.0
            else:
                w_s, w_r = lam_now, args.real_w
            loss = ce + w_s * st if w_s > 0 else ce
            if real is not None:
                loss = loss + w_r * real
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            state["step"] += 1
            run_ce += ce.item()
            run_st += st.item()
            nb += 1
            if state["step"] % 100 == 0:
                writer.add_scalar("train/ce_step", ce.item(), state["step"])
                writer.add_scalar("train/style_step", st.item(), state["step"])
                if real_iter is not None:
                    writer.add_scalar("train/real_mel_step", real.item(), state["step"])
                writer.add_scalar("lambda", lam_now, state["step"])
                writer.add_scalar("weight/style", w_s, state["step"])
                writer.add_scalar("weight/real", w_r, state["step"])
            if args.max_steps and state["step"] >= args.max_steps:
                break

        val = evaluate(model, feat, val_loader, device, args.style_w, args.beta)
        vb = evaluate(model, feat, val_bank, device, args.style_w, args.beta)
        vr = evaluate_real(model, real_val, device)
        state["epoch"] += 1
        epoch = state["epoch"]
        better = val["ce"] < state["best"]
        state["best"], state["bad"] = (val["ce"], 0) if better else (state["best"], state["bad"] + 1)
        extra = {"val_bank": vb, "val_real": vr}
        if better:
            save_atomic({"model": model.state_dict(), **meta, "epoch": epoch, "val": val, **extra}, run / "best.pt")
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "state": state, **meta}, run / "last.pt")
        writer.add_scalars("ce", {"train": run_ce / nb, "val": val["ce"], "val_bank": vb["ce"]}, epoch)
        writer.add_scalars("style", {"train": run_st / nb, "val": val["style"]}, epoch)
        writer.add_scalars("val_nll", {s: val[s] for s in STREAMS}, epoch)
        writer.add_scalars("real_mel", {"val_hum": vr["hum"], "val_nohum": vr["nohum"],
                                        **({"train": run_real / nb} if real_iter else {})}, epoch)
        writer.add_scalar("real_mel/gain", vr["gain"], epoch)
        writer.add_scalar("lr", sched.get_last_lr()[0], epoch)
        print(f"epoch {epoch:3d}  train CE {run_ce / nb:.4f} real {run_real / nb:.4f}  "
              f"val CE {val['ce']:.4f} (mel {val['mel']:.3f}) bank {vb['ce']:.4f} (mel {vb['mel']:.3f})  "
              f"real mel {vr['hum']:.3f}/{vr['nohum']:.3f} gain {vr['gain']:+.3f}"
              f"{' *' if better else '  '} λ {lam(state['step']):.3f} w_s {w_s:.3f} w_r {w_r:.3f} "
              f"{time.time() - t0:.0f}s", flush=True)
        if args.max_steps and state["step"] >= args.max_steps:
            break
    writer.close()
    print(f"完成，最佳 val L_CE {state['best']:.4f} -> {run / 'best.pt'}")


if __name__ == "__main__":
    main()
