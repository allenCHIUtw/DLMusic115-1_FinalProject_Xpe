"""v3 Demo：原曲 → 切除中段 → 用多種哼唱補回（試聽網頁）。

每個片段輸出：
    1. 原曲（POP909 test）
    2. 切除後（遮罩區靜音）
    3. 補全（條件：和弦＋哼唱），哼唱有多種風格：
         乾淨哼唱   σ = 0：原曲旋律本身，只拿掉絕對音高
         一般哼唱   σ = σ*（HumTrans 估計的真人等效強度）
         走音哼唱   σ = 2.5：大量走音、漏音、節奏抖動
         真人哼唱   HumTrans TEST 的一段錄音（不同曲，等於「哼一段新旋律」）
         不哼       只給和弦（對照）
       每種哼唱也附上哼唱本身（擬哼唱以合成音播放；真人哼唱附原始錄音）。

    python src/demo_v3.py --n 1    # 內附 Clean+C seed 0
    python src/demo_v3.py runs/v3_rel_lam0.5_s0_thfit --fit runs/hum_fit_v3/fit.json --n 4
    → 用瀏覽器打開 runs/demo_v3/index.html
    真人哼唱預設用「每人延遲校正」切格點（dataloader/hum_calib.py），不看這段的標註；--hum-align oracle 是舊做法
    真人錄音送進模型前會先把音高吸附到半音（dataloader/hum_snap.py）；--no-snap 關掉
    用自己的哼唱：先用 dataloader/hum_calib.py 校正一次，再加 --hum-wav my.wav --hum-user me
        （錄音從遮罩的第一拍開始，跟著 --bpm 的節拍哼；前面有空白時用 --hum-start 指定第一拍在第幾秒）
    加 --vocal soprano：每個版本多一個人聲演唱版，擬哼唱也改用人聲發聲（聽得到走音）
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_calib import lag_for, load_calib, quantize_window, recording_f0  # noqa: E402
from dataloader.hum_degrade_v3 import DEFAULT_THETA, hum_features  # noqa: E402
from dataloader.hum_snap import snap_hum  # noqa: E402
from dataloader.humtrans_v3 import HUMTRANS_ROOT, best_segment, extract_f0, hum_grid, list_pairs, load_audio  # noqa: E402
from dataloader.POPloader_v3 import (DATA_ROOT, HOLD, MEL, NO_HARM, NO_VEL, REST, STEPS_PER_BAR, STEPS_PER_BEAT,  # noqa: E402
                                     POP909HumInfilling)
from Models.hum_chord_transformer_v3 import load_model  # noqa: E402
from src.generate_v3 import DEFAULT_CHECKPOINT, SR, add_vocal_args, hum_notes, infill, parts_of, render, write_midi, write_page, write_wav  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, nargs="?", default=DEFAULT_CHECKPOINT, help="預設使用 Clean+C seed 0")
    p.add_argument("--fit", type=Path, help="fit.json（取 σ*；沒給用 1）")
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--heavy", type=float, default=2.5, help="走音哼唱的 σ")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--context", type=int, default=2, help="遮罩前後各播幾小節")
    p.add_argument("--bpm", type=float, default=90)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "demo_v3")
    p.add_argument("--hum-align", choices=["calib", "oracle"], default="calib",
                   help="HumTrans 哼唱的時間位移：calib＝該歌手的校正值；oracle＝用這段的標註搜尋（舊做法，實際使用時拿不到）")
    p.add_argument("--no-snap", action="store_true", help="真人錄音不做音高吸附")
    p.add_argument("--hum-wav", type=Path, help="自己的哼唱錄音，每個片段都會多一個用它補全的版本")
    p.add_argument("--hum-user", help="校正時用的名字（hum_calib.py --user）")
    p.add_argument("--hum-start", type=float, default=0.0, help="--hum-wav 的第一拍在錄音的第幾秒")
    add_vocal_args(p)
    args = p.parse_args()
    if args.vocal:
        from src import vocal_v3        # 用到才載入：沒有 score2vocal 時其他功能照常
    if args.hum_wav and not args.hum_wav.is_file():
        p.error(f"找不到 {args.hum_wav}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(args.checkpoint, device)
    sigma_star = json.loads(args.fit.read_text())["sigma_star"] if args.fit else 1.0
    styles = [("乾淨哼唱（σ = 0）", "clean", 0.0), (f"一般哼唱（σ* = {sigma_star:.2f}）", "typical", sigma_star),
              (f"走音哼唱（σ = {args.heavy:g}）", "heavy", args.heavy)]
    # 同一個 seed → 同一批視窗與遮罩，只有哼唱的退化強度不同
    # Clean+C 訓練時關閉了所有走音參數，試聽比較改用預設的擬哼唱參數。
    theta = DEFAULT_THETA if ck.get("sigma_max") == 0 else ck["theta"]
    sets = {key: POP909HumInfilling("test", root=args.data_root, theta=theta, sigma=s, seed=args.seed)
            for _, key, s in styles}
    ds = sets["clean"]
    picks = [int(i) for i in np.random.default_rng(args.seed).choice(len(ds), args.n, replace=False)]

    calib = load_calib()

    def person_lag(name):
        lag, known = lag_for(name, calib)
        if not known:
            print(f"注意：{name or '（沒給 --hum-user）'} 沒有校正過，先用預設延遲 {lag:.2f} 秒；校正方法見 dataloader/hum_calib.py")
        return lag

    mine = None
    if args.hum_wav:
        mine = {"f": recording_f0(args.hum_wav), "audio": load_audio(args.hum_wav), "step": 60 / args.bpm / STEPS_PER_BEAT,
                "start": args.hum_start + person_lag(args.hum_user)}

    # 真人哼唱：每個片段配一段遮罩長度相同的 HumTrans TEST 錄音
    if (HUMTRANS_ROOT / "train_valid_test_keys.json").is_file():
        humtrans = iter(list_pairs(split="TEST", limit=200, seed=args.seed + 7))
    else:
        print("未找到 HumTrans，跳過資料集真人錄音。可設定 HUMTRANS_ROOT 或用 --hum-wav 提供錄音。")
        humtrans = iter(())

    def real_hum(n_steps):
        for name, wav, mid in humtrans:
            g = hum_grid(wav, mid)
            s = best_segment(g["tokens"], g["pitch"], n_steps)
            if s is not None:
                if args.hum_align == "calib":       # 選哪一段仍看標註（demo 取材），但切格點只用校正值
                    g["lag"] = person_lag(name.split("_")[0])
                    step = float(np.median(np.diff(g["edges"])))
                    g["pitch"][s:s + n_steps], g["onset"][s:s + n_steps] = quantize_window(
                        extract_f0(wav), g["edges"][s] + g["lag"], step, n_steps)
                return name, wav, g, s
        return None

    args.out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device).manual_seed(args.seed)
    off = torch.zeros(1, dtype=torch.bool, device=device)
    on = torch.ones(1, dtype=torch.bool, device=device)
    clips = []
    for i in picks:
        sid, _, bar, (a, m) = ds.items[i]
        L = m * STEPS_PER_BAR
        lo, hi = max(0, a - args.context), min(ds.n_bars, a + m + args.context)
        span = slice(lo * STEPS_PER_BAR, hi * STEPS_PER_BAR)
        n_steps = (hi - lo) * STEPS_PER_BAR
        shift = (a - lo) * STEPS_PER_BAR
        base = f"song{sid}_bar{bar}"
        files, vocal_shift = [], None        # 人聲的八度由原曲決定，各版本共用

        def emit(label, key, parts):
            nonlocal vocal_shift
            write_midi(args.out / f"{base}_{key}.mid", parts, args.bpm)
            write_wav(args.out / f"{base}_{key}.wav", render(parts, args.bpm, n_steps))
            files.append((label, f"{base}_{key}"))
            if args.vocal and parts[0][0] == "MELODY":
                stem = f"{base}_{key}_vocal"
                rep = vocal_v3.sing(parts, args.bpm, args.out / stem, args.vocal, args.vocal_renderer, vocal_shift)
                if rep:
                    vocal_shift = rep["shift_semitones"]
                    files.append((f"{label}｜人聲演唱", stem))

        item = {k: v.to(device) for k, v in ds[i].items()}
        x, target, mask, chord = (item[k][None] for k in ("x", "target", "mask", "chord"))
        msk = mask[0].cpu().numpy()
        tgt = target[0].cpu().numpy()
        cut = tgt.copy()
        cut[msk] = [REST, REST, NO_HARM, NO_VEL]
        emit("① 原曲", "original", parts_of(tgt[span]))
        emit("② 切除後（中段靜音）", "cut", parts_of(cut[span]))

        mel = tgt[msk, MEL]
        ref = float(np.median(mel[mel < HOLD])) if (mel < HOLD).any() else 67.0
        hums = []
        for label, key, _ in styles:
            feat = sets[key][i]["hum"]
            hums.append((label, key, feat))
            notes = [(s + shift, n, pch, v) for s, n, pch, v in hum_notes(feat[msk].numpy(), ref)]
            emit(f"   {label}：哼唱本身", f"hum_{key}", [("HUM", notes, 1.0)])
            stem = f"{base}_hum_{key}_vocal"
            if args.vocal and vocal_v3.hum(feat[msk].numpy(), ref, args.bpm, args.out / stem, shift,
                                           args.vocal, args.vocal_renderer):
                files.append((f"   {label}：哼唱本身｜人聲（含走音）", stem))

        def add_recording(label, key, pitch, onset, y, t0, t1):
            import librosa
            feat = torch.zeros_like(item["hum"].cpu())
            feat[mask[0].cpu()] = torch.from_numpy(hum_features(pitch, onset))
            if not args.no_snap:        # 只處理真人錄音；擬哼唱是要展示走音程度，維持原樣
                feat = snap_hum(feat[None], mask.cpu())[0]
            hums.append((label, key, feat))
            clip = librosa.resample(y[int(max(t0, 0) * 16000):int(t1 * 16000)], orig_sr=16000, target_sr=SR)
            write_wav(args.out / f"{base}_hum_{key}_audio.wav", clip)
            files.append((f"   {label}：原始錄音（原速）", f"{base}_hum_{key}_audio"))

        rh = real_hum(L)
        if rh:
            name, wav, g, s = rh
            add_recording(f"真人哼唱（HumTrans {name}，不同曲）", "real", g["pitch"][s:s + L], g["onset"][s:s + L],
                          load_audio(wav), g["edges"][s] + g["lag"], g["edges"][s + L] + g["lag"])
        if mine:
            pitch, onset = quantize_window(mine["f"], mine["start"], mine["step"], L)
            if np.isfinite(pitch).any():
                add_recording("我的哼唱", "mine", pitch, onset, mine["audio"], mine["start"], mine["start"] + L * mine["step"])
            else:
                print("注意：--hum-wav 在這段時間內沒有偵測到哼唱，這個片段略過；請檢查 --hum-start")

        for label, key, feat in hums:
            out = infill(model, x, mask, chord, feat[None].to(device), on, on, args.temperature, gen)[0].cpu().numpy()
            emit(f"③ 補全：{label}", f"fill_{key}", parts_of(out[span]))
        out = infill(model, x, mask, chord, item["hum"][None], on, off, args.temperature, gen)[0].cpu().numpy()
        emit("③ 補全：不哼（只給和弦，對照）", "fill_nohum", parts_of(out[span]))

        sec = 60 / args.bpm * 4
        head = f"歌曲 {sid}：切除 {(a - lo) * sec:.1f}–{(a + m - lo) * sec:.1f} 秒（{m} 小節）後補回"
        clips.append((head, files))
        print(head)
    write_page(args.out / "index.html", clips, title="Hum-to-Inpaint v3 Demo",
               note="先聽原曲與切除後的版本，再比較不同哼唱補回的結果。哼唱只決定旋律走向；"
                    "調性、和聲與伴奏由前後文和和弦決定。真人哼唱來自不同歌曲，等於用哼唱寫一段新旋律。")
    print(f"用瀏覽器打開 {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
