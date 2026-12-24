"""真人哼唱或樂器旋律 → Transformer 補全。每次輸入一段 4/4 的 2 或 4 小節。

從 v35_merge/ 執行，例如
  python experiments/melody_input/run.py hum.wav --checkpoint MODEL --bpm 90 --delay 0.12 --bars 2 --out runs/my_hum
  python experiments/melody_input/run.py hum.wav --checkpoint MODEL --bpm 90 --hum-user me --hum-start 0 --bars 2 --out runs/my_demo
  python experiments/melody_input/run.py score2vocal/examples/piano.mid --checkpoint MODEL --source piano --bars 4 --out runs/my_piano
  python experiments/melody_input/run.py violin.wav --checkpoint MODEL --source violin --bpm 90 --bars 2 --out runs/my_violin

錄音從缺口第一拍開始計時，保留休止。--start 是缺口起點秒數，--delay 是額外的錄音延遲。
未指定 BPM 的真人哼唱會估速。校正時重複提供 --calibrate 已知哼唱.wav 指定旋律.mid。
指定 --hum-user 時沿用本機 demo_v3 的 hum_calib，預設 90 BPM。主幹沒有該模組時可改用 --delay。
--f0 swift 使用 swift-f0 0.3.0。--f0 basic-pitch 用單音 contour，和樂器 WAV 轉譜的 --basic-pitch 分開。
預設以 POP909 val 的一個視窗為上下文。其他程式可直接使用 experiments.melody_input.frontend.condition。
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "score2vocal"), str(ROOT.parent / "score2vocal")]
from experiments.melody_input.frontend import (audio_frames, calibrate, condition, estimate_bpm,
                                                pack_condition, recording_features, time_grid, voiced_features)
from experiments.melody_input.trackers import THRESHOLDS
from dataloader.POPloader_v3 import DATA_ROOT, POP909HumInfilling, STEPS_PER_BAR, STEPS_PER_BEAT
from Models.hum_chord_transformer_v3 import load_model
from src.generate_v3 import infill, parts_of, render, write_midi, write_wav


def transcribe(args, offset, steps):
    """Basic Pitch 以秒為單位輸出複音音符，使用演奏的實際 BPM 換算拍數。"""
    from score2vocal.io_score import write_midi as save_score
    from score2vocal.pipeline import load_config
    from score2vocal.select_part import make_mono
    from score2vocal.types import Note, Part, Score

    program = load_config("sources")[args.source]["programs"][0]
    part = Part(args.source, program)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [args.basic_pitch, tmp, str(args.input.resolve()), "--save-note-events",
               "--model-serialization", "tflite"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr[-1500:] or result.stdout[-1500:])
        with next(Path(tmp).glob("*.csv")).open() as f:
            for row in csv.DictReader(f):
                a = max(0, (float(row["start_time_s"]) - offset) * args.bpm / 60)
                b = min(steps / STEPS_PER_BEAT, (float(row["end_time_s"]) - offset) * args.bpm / 60)
                pitch = int(row["pitch_midi"])
                if b - a > 1 / 480 and pitch >= args.min_pitch:
                    part.notes.append(Note(a, b, pitch, max(1, int(row["velocity"]))))
    if not part.notes:
        raise ValueError("錄音指定範圍找不到音符")
    if args.source == "piano":
        # 鋼琴同時彈下的音可能相差幾毫秒，先合併同一格的起音再取上聲部。
        upper = []
        for note in sorted(part.notes, key=lambda n: (round(n.start * STEPS_PER_BEAT), -n.pitch)):
            if upper and (round(note.start * STEPS_PER_BEAT) == round(upper[-1].start * STEPS_PER_BEAT)
                          or (note.start < upper[-1].end - .125 and note.pitch < upper[-1].pitch - 7)):
                continue
            upper.append(note)
        part.notes = upper
    # 單音樂器有殘響時，同時發聲的舊音不可遮掉下一個較低的新音。
    part.notes = make_mono(part.notes)
    return save_score(args.out / "transcribed.mid", Score([part], [(0., args.bpm)]))


def instrument(args, steps, offset):
    from score2vocal.io_score import read_score
    from score2vocal.pipeline import run

    midi = args.input if args.is_midi else transcribe(args, offset, steps)
    run(midi, args.out, source=args.source, voice=args.voice, part=args.part, renderer=args.renderer)
    vocal = read_score(args.out / "vocal.mid")
    edges = np.array([vocal.sec(i / STEPS_PER_BEAT) for i in range(steps + 1)])
    if args.feed == "wav":
        frames = audio_frames(args.out / "vocal.wav", args.f0, args.threshold)
    else:
        # 與試聽用的人聲使用同一條 F0，避免合成後再轉錄的誤差。
        curve = np.loadtxt(args.out / f"f0_{args.voice}.csv", delimiter=",", skiprows=1, ndmin=2)
        pitch = np.full(len(curve), np.nan)
        voiced = curve[:, 1] > 0
        pitch[voiced] = 69 + 12 * np.log2(curve[voiced, 1] / 440)
        starts = [vocal.sec(n.start) for n in vocal.parts[0].notes]
        frames = curve[:, 0], pitch, starts
    return frames, edges


def prepare(args, mask):
    steps = int(mask.sum())
    if args.hum_user is not None:
        # demo_v3 的「我的哼唱」模式。沿用實際遮罩長度，不用目標 MIDI 選段。
        from dataloader.hum_calib import lag_for, load_calib, quantize_window
        delay, known = lag_for(args.hum_user, load_calib())
        if not known:
            print(f"{args.hum_user} 尚無校正資料，使用 Demo 預設延遲 {delay:.2f} 秒")
        bpm = args.bpm if args.bpm is not None else 90.
        step = 60 / bpm / STEPS_PER_BEAT
        start = args.start + delay
        f = voiced_features(recording_features(args.input, args.f0), args.f0, args.threshold)
        pitch, onset = quantize_window(f, start, step, steps)
        return pack_condition(mask, pitch, onset, args.snap), start + np.arange(steps + 1) * step, delay
    delay = args.delay
    if args.calibrate:
        if any(w.resolve() == args.input.resolve() for w, _ in args.calibrate):
            raise ValueError("請用獨立錄音校正，不能使用待補片段")
        delay = calibrate(args.calibrate, args.f0, args.threshold)
    offset = args.start + delay
    if args.source == "hum":
        frames = audio_frames(args.input, args.f0, args.threshold)
        if args.bpm is None:
            args.bpm = estimate_bpm(frames[2])
        edges = time_grid(steps, args.bpm, offset)
    else:
        frames, edges = instrument(args, steps, offset)
    return condition(mask, frames, edges, snap=args.snap), edges, delay


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("--source", choices=["hum", "piano", "violin", "trumpet"], default="hum")
    parser.add_argument("--part", help="選用指定的 MIDI 聲部名稱")
    parser.add_argument("--min-pitch", type=int, default=0, help="樂器錄音的旋律最低 MIDI 音高，用於排除低音伴奏")
    parser.add_argument("--bars", type=int, choices=[2, 4], required=True)
    parser.add_argument("--bpm", type=float, help="錄音的四分音符速度，MIDI 自動讀譜")
    parser.add_argument("--start", "--hum-start", type=float, default=0., help="第一拍在錄音中的秒數，不含個人延遲")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--delay", type=float, default=0.)
    group.add_argument("--hum-user", help="沿用本機 demo_v3 的使用者名稱與校正值")
    group.add_argument("--calibrate", nargs=2, action="append", type=Path, metavar=("WAV", "MID"))
    parser.add_argument("--f0", choices=list(THRESHOLDS), default="pyin")
    parser.add_argument("--threshold", type=float, help="覆寫所選模型的有聲門檻")
    parser.add_argument("--snap", action="store_true", help="推論前校正音準並吸附到半音")
    parser.add_argument("--voice", choices=["soprano", "alto", "tenor", "bass"], default="soprano")
    parser.add_argument("--renderer", choices=["timidity", "svs"], default="timidity")
    parser.add_argument("--feed", choices=["curve", "wav"], default="curve", help="樂器合成人聲的輸入來源")
    parser.add_argument("--basic-pitch", default=os.environ.get("BASIC_PITCH", "basic-pitch"))
    parser.add_argument("--checkpoint", type=Path, required=True, help="主幹 v3 或 v3.5 的模型目錄或 .pt")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT if DATA_ROOT.exists()
                        else Path.home() / "data/POP909-Dataset/POP909")
    parser.add_argument("--window", type=int, default=0, help="指定相同遮罩長度的 POP909 val 視窗索引")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.threshold is None:
        args.threshold = THRESHOLDS[args.f0]
    args.is_midi = args.input.suffix.lower() in (".mid", ".midi")
    if args.is_midi and (args.source == "hum" or args.start or args.delay or args.bpm is not None):
        parser.error("MIDI 請指定 --source 樂器，從第一拍讀取，速度依譜面決定")
    if args.source != "hum" and not args.is_midi and args.bpm is None:
        parser.error("樂器錄音需要 --bpm")
    if args.calibrate and args.source != "hum":
        parser.error("--calibrate 僅供真人哼唱使用")
    if args.hum_user is not None:
        if args.source != "hum":
            parser.error("--hum-user 僅供真人哼唱使用")
        if not (ROOT / "dataloader/hum_calib.py").is_file():
            parser.error("此版本缺少 dataloader/hum_calib.py，請改用 --delay 指定已校正的秒數")
    if args.bpm is not None and not 0 < args.bpm < float("inf"):
        parser.error("--bpm 需為有限正數")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold 應介於 0 至 1")
    if not 0 <= args.min_pitch <= 127 or (args.min_pitch and (args.is_midi or args.source == "hum")):
        parser.error("--min-pitch 僅供樂器錄音使用，範圍 0 至 127")
    if args.part and not args.is_midi:
        parser.error("--part 僅供 MIDI 使用")
    if not args.input.is_file():
        parser.error(f"找不到輸入檔 {args.input}")
    args.out.mkdir(exist_ok=True, parents=True)
    ds = POP909HumInfilling("val", root=args.data_root, mask_bars=(args.bars,), sigma=0.)
    item = ds[args.window]
    x, mask, chord = (item[k] for k in ("x", "mask", "chord"))
    hum, edges, delay = prepare(args, mask)
    bpm = 60 * 4 * args.bars / (edges[-1] - edges[0])
    model, _ = load_model(args.checkpoint)
    enabled = torch.ones(1, dtype=torch.bool)
    seq = infill(model, x[None], mask[None], chord[None], hum[None], enabled, enabled,
                 gen=torch.Generator().manual_seed(args.seed))[0]
    assert torch.equal(seq[~mask], x[~mask])
    np.savez_compressed(args.out / "input.npz", x=x.numpy(), mask=mask.numpy(),
                        chord=chord.numpy(), hum=hum.numpy(), edges=edges, generated=seq.numpy())
    lo, hi = torch.where(mask)[0][[0, -1]].tolist()
    # 先解碼完整音符，再裁切跨進缺口的延音。
    full = parts_of(seq.numpy())
    gap = [(track, [(max(a, lo) - lo, min(a + n, hi + 1) - max(a, lo), p, v)
                    for a, n, p, v in notes if a <= hi and a + n > lo], vol)
           for track, notes, vol in full]
    for name, parts, length in [("infill", full, len(seq)), ("gap", gap, hi + 1 - lo)]:
        write_midi(args.out / f"{name}.mid", parts, bpm)
        write_wav(args.out / f"{name}.wav", render(parts, bpm, length))
    song, _, start, span = ds.items[args.window]
    report = dict(source=args.source, input=args.input.name, checkpoint=args.checkpoint.resolve().parent.name
                  if args.checkpoint.is_file() else args.checkpoint.name, seed=args.seed, song=song,
                  window=args.window, start_bar=start, span=span, bpm=bpm, delay=delay, start=args.start,
                  hum_user=args.hum_user, alignment="demo_v3" if args.hum_user is not None else "explicit_or_estimated",
                  feed="recording" if args.source == "hum" else args.feed, snap=args.snap,
                  f0=args.f0 if args.source == "hum" or args.feed == "wav" else "score2vocal",
                  threshold=args.threshold if args.source == "hum" or args.feed == "wav" else None,
                  mask_steps=int(mask.sum()), voiced_steps=int(hum[:, 1].sum()), onsets=int(hum[:, 2].sum()))
    summary = json.dumps(report, ensure_ascii=False, indent=2)
    (args.out / "input.json").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
