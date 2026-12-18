"""【V5A1】Xpe 版，從 115_1_DLmusic_Final_project_team15 的 src/demo_simple_v5.py 複製、獨立維護（說明見 README_v5A1.md）。

v5 簡易 demo：挑一首 POP909 歌、挖掉幾小節，用「你的哼唱」補回來。

流程（對應 v5 圖 (B) 推論）：
    1. 取歌曲第 --bar 小節起的 --bars 小節當遮罩 M，前後補足成 16 小節視窗
    2. 哼唱來源（二選一）：
         --hum my.wav   自己的錄音：pYIN → 16 分格（hum_from_audio），用 --bpm 的速度哼
         不給           用原曲旋律做擬哼唱（--sigma 控制走音程度，0 = 乾淨）
    3. MaskGIT 式補全（--rounds，0 = 由左到右）
    4. 輸出 原曲 / 挖掉後 / 哼唱 / 補全（和弦＋哼唱）/ 補全（只給和弦）的 MIDI、WAV 與 index.html

步驟一：先產生「挖掉後」的音檔，跟著它哼（空白處就是要哼的地方）
    python src/demo_simple_v5a1.py runs/<run> --song 050 --bar 20 --bars 4
    → 播 runs/demo_simple_v5a1/song050_bar20_cut.wav，畫面會印出空白從第幾秒開始

步驟二：把錄音丟進來
    python src/demo_simple_v5a1.py runs/<run> --song 050 --bar 20 --bars 4 --hum my_hum.wav --hum-start 0
    --hum-start：錄音裡「空白段開頭」在第幾秒（只錄空白段就填 0；跟著整段 cut.wav 錄就填步驟一印的秒數）
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_degrade_v5a1 import DEFAULT_THETA, hum_features, simulate_hum  # noqa: E402
from dataloader.POPloader_v5a1 import (DATA_ROOT, HOLD, MASK_ID, MEL, NO_HARM, NO_VEL, REST,  # noqa: E402
                                     STEPS_PER_BAR, STEPS_PER_BEAT, _sounding, load_all)
from Models.hum_chord_transformer_v5a1 import load_model  # noqa: E402
from src.generate_v5a1 import SR, hum_notes, infill, parts_of, render, write_midi, write_page, write_wav  # noqa: E402

N_BARS = 16


def locate(segments, bar):
    """把「全曲第 bar 個 4/4 小節」對到 (段落, 段內小節)；三拍子段落已被 load_song 去掉。"""
    for seg in segments:
        n = len(seg["tokens"])
        if bar < n:
            return seg, bar
        bar -= n
    return None, None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, help="run 資料夾（讀 best.pt）或 .pt")
    p.add_argument("--song", default="050", help="POP909 歌曲編號，例如 050")
    p.add_argument("--bar", type=int, default=8, help="遮罩從全曲第幾個 4/4 小節開始（0 起算）")
    p.add_argument("--bars", type=int, default=4, choices=range(1, 13), metavar="1–12",
                   help="遮罩幾小節（訓練時是 2 或 4）")
    p.add_argument("--hum", type=Path, help="自己的哼唱錄音（wav / mp3 等 librosa 讀得到的格式）")
    p.add_argument("--hum-start", type=float, default=0.0, help="錄音中遮罩段開頭的秒數")
    p.add_argument("--sigma", type=float, default=0.0, help="沒給 --hum 時，擬哼唱的退化強度")
    p.add_argument("--fit", type=Path, help="fit.json（checkpoint 沒存 θ 時才用）")
    p.add_argument("--rounds", type=int, default=10, help="MaskGIT 輪數；0 = 由左到右")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bpm", type=float, default=90, help="播放與哼唱的速度")
    p.add_argument("--context", type=int, default=2, help="輸出時遮罩前後各留幾小節")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "demo_simple_v5a1")
    args = p.parse_args()

    # ---- 1. 取 16 小節視窗
    songs = load_all(args.data_root)
    sid = args.song.zfill(3)
    if not songs.get(sid):
        sys.exit(f"找不到歌曲 {sid}（或整首不是 4/4）")
    total = sum(len(s["tokens"]) for s in songs[sid])
    seg, bar = locate(songs[sid], args.bar)
    if seg is None or bar + args.bars > len(seg["tokens"]):
        sys.exit(f"歌曲 {sid} 共 {total} 個 4/4 小節，各段長度 {[len(s['tokens']) for s in songs[sid]]}；"
                 f"遮罩 [{args.bar}, {args.bar + args.bars}) 必須落在同一段內")
    if len(seg["tokens"]) < N_BARS:
        sys.exit(f"這一段只有 {len(seg['tokens'])} 小節，不足 {N_BARS} 小節的視窗，換一個 --bar")
    if args.bars > N_BARS - 2:
        sys.exit("遮罩前後至少各要 1 小節上下文")
    b = int(np.clip(bar - (N_BARS - args.bars) // 2, 0, len(seg["tokens"]) - N_BARS))   # 遮罩盡量置中
    a = bar - b
    if not 1 <= a <= N_BARS - args.bars - 1:
        sys.exit("遮罩太靠近段落開頭或結尾（前後至少要各 1 小節），換一個 --bar")
    tokens = seg["tokens"][b:b + N_BARS].reshape(-1, 4)
    chord = seg["chord"][b:b + N_BARS]
    lo, hi = a * STEPS_PER_BAR, (a + args.bars) * STEPS_PER_BAR
    L = hi - lo
    if not (tokens[lo:hi, MEL] < HOLD).any():
        print("⚠ 遮罩區原本沒有旋律起音（可能是間奏），補全結果可能主要是伴奏")

    # ---- 2. 模型與哼唱
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(args.checkpoint, device)
    theta = ck.get("theta") or (json.loads(args.fit.read_text())["theta"] if args.fit else DEFAULT_THETA)

    step_sec = 60 / args.bpm / STEPS_PER_BEAT
    c0, c1 = max(0, a - args.context), min(N_BARS, a + args.bars + args.context)
    span = slice(c0 * STEPS_PER_BAR, c1 * STEPS_PER_BAR)
    n_steps = (c1 - c0) * STEPS_PER_BAR
    shift = lo - c0 * STEPS_PER_BAR
    gap0, gap1 = shift * step_sec, (shift + L) * step_sec

    if args.hum:
        from dataloader.humtrans_audio_v5a1 import hum_from_audio
        pitch, onset = hum_from_audio(str(args.hum), args.bpm, L, start=args.hum_start)
        hum_src = f"你的哼唱（{args.hum.name}）"
    else:
        rng = np.random.default_rng(args.seed)
        pitch, onset = simulate_hum(tokens[lo:hi, MEL], theta, args.sigma, rng, lead_pitch=_sounding(tokens[:lo, MEL]))
        hum_src = f"擬哼唱（原曲旋律，σ = {args.sigma:g}）"
    voiced = np.isfinite(pitch).mean()
    print(f"哼唱：{hum_src}，有聲比例 {voiced:.0%}")
    if voiced < 0.2:
        print("⚠ 有聲比例很低：檢查 --hum-start 與 --bpm 是否對齊，或錄音是否太小聲")
    hum = np.zeros((len(tokens), 3), np.float32)
    front = ck.get("front", "id")       # 和訓練同一個前端 φ
    if args.hum and ck.get("hum_src", "pyin") == "humtrans":
        # 模型是用 HumTrans MIDI 當哼唱訓練的；使用者錄音沒有 MIDI，只能用 pYIN＋逐音半音量化近似（不是完美轉譜）
        print("⚠ 這個模型的哼唱來源是 humtrans（MIDI 標註）；你的錄音改用 pYIN＋逐音半音量化（φ = q）近似")
        front = "q"
    hum[lo:hi] = hum_features(pitch, onset, front)

    target = torch.from_numpy(tokens.copy()).to(device)
    mask = torch.zeros(len(tokens), dtype=torch.bool, device=device)
    mask[lo:hi] = True
    x = torch.where(mask[:, None], torch.tensor(MASK_ID, device=device), target)
    x, mask = x[None], mask[None]
    chord_t = torch.from_numpy(chord.copy()).long().to(device)[None]
    hum_t = torch.from_numpy(hum).to(device)[None]
    on = torch.ones(1, dtype=torch.bool, device=device)
    off = torch.zeros(1, dtype=torch.bool, device=device)
    gen = torch.Generator(device).manual_seed(args.seed)

    # ---- 3. 補全
    with torch.no_grad():
        fill = infill(model, x, mask, chord_t, hum_t, on, on, args.temperature, gen, args.rounds)[0].cpu().numpy()
        fill_nohum = infill(model, x, mask, chord_t, hum_t, on, off, args.temperature, gen, args.rounds)[0].cpu().numpy()

    # ---- 4. 輸出
    args.out.mkdir(parents=True, exist_ok=True)
    base = f"song{sid}_bar{args.bar}"
    files = []

    def emit(label, key, parts):
        write_midi(args.out / f"{base}_{key}.mid", parts, args.bpm)
        write_wav(args.out / f"{base}_{key}.wav", render(parts, args.bpm, n_steps))
        files.append((label, f"{base}_{key}"))

    cut = tokens.copy()
    cut[lo:hi] = [REST, REST, NO_HARM, NO_VEL]
    mel = tokens[lo:hi, MEL]
    ref = float(np.median(mel[mel < HOLD])) if (mel < HOLD).any() else 67.0
    emit("① 原曲", "original", parts_of(tokens[span]))
    emit(f"② 挖掉後（{gap0:.1f}–{gap1:.1f} 秒靜音，跟著這段哼）", "cut", parts_of(cut[span]))
    notes = [(s + shift, n, pch, v) for s, n, pch, v in hum_notes(hum[lo:hi], ref)]
    emit(f"③ {hum_src}：量化後（以原曲音域播放）", "hum", [("HUM", notes, 1.0)])
    if args.hum:
        import librosa
        y, _ = librosa.load(str(args.hum), sr=SR, offset=max(args.hum_start, 0), duration=L * step_sec)
        write_wav(args.out / f"{base}_hum_audio.wav", y)
        files.append(("   原始錄音（遮罩段）", f"{base}_hum_audio"))
    emit("④ 補全：和弦＋哼唱", "fill", parts_of(fill[span]))
    emit("⑤ 補全：只給和弦（對照）", "fill_nohum", parts_of(fill_nohum[span]))

    mode = f"MaskGIT {args.rounds} 輪" if args.rounds else "由左到右"
    head = f"歌曲 {sid}：第 {args.bar}–{args.bar + args.bars - 1} 小節（{args.bars} 小節），{mode}"
    write_page(args.out / "index.html", [(head, files)], title="Hum2Edit v5 簡易 Demo",
               note=f"模型 {args.checkpoint.name}，{args.bpm:g} BPM。挖掉的段落在 {gap0:.1f}–{gap1:.1f} 秒。"
                    "哼唱只決定旋律走向；調性、和聲與伴奏由前後文和和弦決定。")
    print(head)
    print(f"挖掉的段落在 cut.wav 的 {gap0:.1f}–{gap1:.1f} 秒（{args.bpm:g} BPM，每小節 {16 * step_sec:.2f} 秒）")
    print(f"用瀏覽器打開 {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
