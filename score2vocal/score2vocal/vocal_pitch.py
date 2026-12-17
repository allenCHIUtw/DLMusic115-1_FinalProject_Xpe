"""從單音人聲譜預測音高偏差，不改動音符起訖時間。"""
import json
from pathlib import Path

import numpy as np

from .types import F0Curve


def design(notes, score, hop=0.01):
    """每個有譜音的 frame 一列。音高差只使用相鄰音，與整段移調無關。"""
    if not notes:
        raise ValueError("人聲譜沒有音符")
    start = np.array([score.sec(n.start) for n in notes])
    end = np.array([score.sec(n.end) for n in notes])
    pitch = np.array([n.pitch for n in notes], dtype=float)
    if np.any(start[1:] < end[:-1]) or np.any(end <= start):
        raise ValueError("需要依時間排序且不重疊的單音旋律")
    size = int(np.ceil(end[-1] / hop)) + 1
    idx = np.full(size, -1)
    for j, (a, b) in enumerate(zip(np.rint(start/hop).astype(int), np.rint(end/hop).astype(int))):
        idx[a:b] = j
    frames = np.flatnonzero(idx >= 0)
    i = idx[frames]
    elapsed = np.maximum(0., frames * hop - start[i])
    remaining = np.maximum(0., end[i] - frames * hop)
    connected = start[1:] - end[:-1] < .08
    intervals = np.clip(np.diff(pitch), -7, 7) * connected
    prev = np.r_[0., -intervals][i]
    nxt = np.r_[intervals, 0.][i]
    features = []
    for t, delta in ((elapsed, prev), (remaining, nxt)):
        for scale in (.035, .15):
            decay = np.exp(-t / scale)
            features.extend([decay, decay * delta, decay * np.sign(delta)])
    return size, frames, pitch[i], np.stack(features, axis=1)


def predict(x, weights):
    # TiMidity 的 MIDI pitch bend 範圍是 ±2 半音。
    return np.clip(x @ weights, -2., 2.)


def load_curve_model(path):
    model = json.loads(Path(path).read_text())
    weights = np.asarray(model["weights"], dtype=float)
    if model["version"] != 1 or weights.shape != (12,) or not np.isfinite(weights).all():
        raise ValueError("模型格式或權重有誤")

    def curve(notes, score, config):
        size, frames, pitch, x = design(notes, score, config.hop)
        midi = np.full(size, np.nan)
        midi[frames] = pitch + predict(x, weights)
        return F0Curve(config.hop, midi)

    return curve
