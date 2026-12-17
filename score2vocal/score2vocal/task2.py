"""獨立輸出合成人聲與遮罩條件。譜面時間已知，全程無錄音延遲補償。"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .expression import make_curve
from .io_score import read_score, write_midi
from .pipeline import load_config, run
from .select_part import make_mono
from .types import Note, Part, Score
from .vocal_pitch import load_curve_model


def transcribe(src, out, source, bpm):
    """以第一拍為錄音原點。先按已知速度量化 Basic Pitch 的秒數，再取旋律。"""
    if bpm is None or not np.isfinite(bpm) or bpm <= 0:
        raise ValueError("樂器 WAV 需要指定正確的 --bpm")
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [os.getenv("BASIC_PITCH", "basic-pitch"), tmp, str(src.resolve()),
               "--save-note-events", "--model-serialization", "tflite"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        with next(Path(tmp).glob("*.csv")).open() as stream:
            rows = list(csv.DictReader(stream))
    notes = []
    for row in rows:
        a, b = (round(float(row[key]) * bpm / 60 * 4) / 4
                for key in ("start_time_s", "end_time_s"))
        notes.append(Note(a, max(a + .25, b), int(row["pitch_midi"]), int(row["velocity"])))
    if not notes:
        raise ValueError("WAV 轉譜沒有找到音符")
    # 鋼琴交給 skyline 排除延續的低音，獨奏樂器則消除殘響造成的重疊。
    part = Part(source, load_config("sources")[source]["programs"][0],
                notes if source == "piano" else make_mono(notes))
    out.mkdir(parents=True, exist_ok=True)
    return write_midi(out / "transcribed.mid", Score([part], [(0., bpm)]))


def vocal_frames(out, voice):
    """與試聽 WAV 使用同一條控制曲線，保留譜面起音、休止與速度變化。"""
    score = read_score(out / "vocal.mid")
    if len(score.parts) != 1:
        raise ValueError("只接受單一人聲旋律")
    curve = np.loadtxt(out / f"f0_{voice}.csv", delimiter=",", skiprows=1, ndmin=2)
    pitch = np.full(len(curve), np.nan)
    voiced = curve[:, 1] > 0
    pitch[voiced] = 69 + 12 * np.log2(curve[voiced, 1] / 440)
    starts = [score.sec(n.start) for n in score.parts[0].notes]
    return score, curve[:, 0], pitch, starts


def grid_features(times, pitch, starts, edges):
    """與 hum_degrade_v3.quantize_f0 + hum_features 使用相同格點定義。"""
    # 多取前一格，避免把延續到缺口內的長音當成重新起音。
    bounds = np.r_[2 * edges[0] - edges[1], edges]
    cuts = np.searchsorted(times, bounds)
    values = np.full(len(bounds) - 1, np.nan)
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        v = pitch[a:b]
        voiced = np.isfinite(v)
        if b > a and voiced.mean() >= .5:
            values[i] = np.median(v[voiced])
    prev, p = values[:-1], values[1:]
    voiced = np.isfinite(p)
    onset = ~np.isfinite(prev) | (np.abs(p - prev) >= .75)
    indices = np.searchsorted(edges, starts, side="right") - 1
    onset[indices[(indices >= 0) & (indices < len(p))]] = True
    if not voiced.any():
        raise ValueError("這段譜面沒有有效音高，請確認起點與旋律聲部")
    relative = np.where(voiced, p - np.median(p[voiced]), 0.)
    return np.stack([relative, voiced, voiced & onset], axis=1).astype(np.float32)


def condition(score, times, pitch, starts, mask, start_beat=0.):
    """start_beat 為來源譜的四分音符拍數，mask 決定放入目標視窗的位置。"""
    if mask.ndim != 1 or mask.dtype != np.bool_:
        raise ValueError("mask 必須是一維布林陣列")
    ids = np.flatnonzero(mask)
    if len(ids) not in (32, 64) or np.any(np.diff(ids) != 1):
        raise ValueError("需要連續 32 或 64 格的遮罩")
    if not np.isfinite(start_beat) or start_beat < 0:
        raise ValueError("來源起點必須是非負拍數")
    end = start_beat + len(ids) / 4
    for i, (beat, num, den) in enumerate(score.meters):
        following = score.meters[i+1][0] if i+1 < len(score.meters) else np.inf
        if beat < end and following > start_beat and (num, den) != (4, 4):
            raise ValueError("目前的遮罩條件僅支援 4/4")
    edges = np.array([score.sec(start_beat + i / 4) for i in range(len(ids) + 1)])
    hum = np.zeros((len(mask), 3), dtype=np.float32)
    hum[mask] = grid_features(times, pitch, starts, edges)
    return hum, edges


def export(src, out, source, model=None, voice="soprano", part=None, bars=2,
           mask_bar=7, start_beat=0., renderer="timidity", bpm=None):
    if bars not in (2, 4) or not 1 <= mask_bar <= 15 - bars:
        raise ValueError("16 小節視窗需保留前後文，遮罩長度限 2 或 4 小節")
    out = Path(out)
    curve_fn = load_curve_model(model) if model else make_curve
    wav = Path(src).suffix.lower() == ".wav"
    if wav and part or not wav and bpm is not None:
        raise ValueError("--part 只適用於樂器譜，--bpm 只適用於 WAV")
    score_path = transcribe(Path(src), out, source, bpm) if wav else src
    run(score_path, out, source=source, voice=voice, part=part, method="skyline",
        renderer=renderer, curve_fn=curve_fn)
    mask = np.zeros(256, dtype=bool)
    mask[mask_bar*16:(mask_bar+bars)*16] = True
    hum, edges = condition(*vocal_frames(out, voice), mask, start_beat)
    np.savez_compressed(out / "input.npz", hum=hum, mask=mask, edges=edges)
    report = dict(input=str(src), source=source, voice=voice, model=str(model) if model else "rules",
                  start_beat=start_beat, mask_bar=mask_bar, bars=bars, delay=0.,
                  voiced_steps=int(hum[:, 1].sum()), onsets=int(hum[:, 2].sum()))
    (out / "input.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path, help="WAV、MIDI 或可由 MuseScore 匯入的樂器譜")
    p.add_argument("--bpm", type=float, help="WAV 的固定速度，第一拍為第 0 秒")
    p.add_argument("--source", choices=load_config("sources"), required=True)
    p.add_argument("--voice", choices=load_config("voices"), default="soprano")
    p.add_argument("--part")
    p.add_argument("--model", type=Path, help="train_pitch 輸出的 pitch.json，省略時用原規則")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bars", type=int, choices=(2, 4), default=2)
    p.add_argument("--start-beat", type=float, default=0., help="來源起點，四分音符拍數，從 0 算")
    p.add_argument("--mask-bar", type=int, default=7, help="目標視窗內的起始小節，從 0 算")
    p.add_argument("--renderer", choices=("timidity", "none"), default="timidity")
    args = p.parse_args()
    if args.renderer == "none":
        args.renderer = None
    print(json.dumps(export(**vars(args)), indent=2))
