"""把一段單一母音的音階錄音做成 SoulX-Singer 的參考歌聲（在 .venv-soulx 執行）。

    .venv-soulx/bin/python tools/make_singer.py INPUT.wav assets/singers/female zh_wu1
只用在取得同意或授權允許的錄音上。
"""
import json
import sys

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter

SR, HOP = 24000, 480


def main(src, dst, phone, max_sec=12.0):
    y, _ = librosa.load(src, sr=SR)
    y, _ = librosa.effects.trim(y, top_db=35)
    y = y[:int(max_sec * SR)] / np.abs(y).max() * 0.7
    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=1100, sr=SR, frame_length=2048, hop_length=HOP)
    n = len(y) // HOP
    f0, voiced = np.nan_to_num(f0[:n]), voiced[:n]
    midi = np.where(voiced, librosa.hz_to_midi(np.maximum(f0, 1)), np.nan)
    ok = np.flatnonzero(voiced)
    smooth = median_filter(np.interp(np.arange(n), ok, midi[ok]), 21)       # 0.42 秒：濾掉抖音
    label = np.where(median_filter(voiced.astype(int), 9) > 0, np.round(smooth), 0).astype(int)
    runs = []
    for k, p in enumerate(label):
        if runs and runs[-1][0] == p:
            runs[-1][1] += 1
        elif runs and runs[-1][1] < 10:         # 太短的併入下一段
            runs[-1] = [p, runs[-1][1] + 1]
        else:
            runs.append([p, 1])
    sf.write(dst + ".wav", y[:n * HOP], SR)
    meta = {"phoneme": " ".join(phone if p else "<SP>" for p, _ in runs),
            "duration": " ".join(f"{c * HOP / SR:.2f}" for _, c in runs),
            "note_pitch": " ".join(str(p) for p, _ in runs),
            "note_type": " ".join("2" if p else "1" for p, _ in runs),
            "f0": " ".join(f"{h:.1f}" for h in np.where(voiced, f0, 0))}
    open(dst + ".json", "w", encoding="utf-8").write(json.dumps(meta, ensure_ascii=False))
    print(dst, f"{n * HOP / SR:.1f}s", meta["note_pitch"])


if __name__ == "__main__":
    main(*sys.argv[1:4])
