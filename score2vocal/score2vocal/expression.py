"""階段 3：音符 → 演唱音高曲線（滑音、抖音、走音）。

sigma = 0 時音準完美，只有滑音和抖音；sigma > 0 時加上走音，用來做「哼唱」。
之後可以換成 v3 的 simulate_hum（θ_g 已從 HumTrans 擬合），只要輸出同樣的 F0Curve。
"""
from dataclasses import dataclass

import numpy as np

from .types import F0Curve


@dataclass
class ExpressionConfig:
    hop: float = 0.01
    glide_sec: float = 0.06         # 從前一個音滑過來的時間
    vibrato_hz: float = 5.5
    vibrato_depth: float = 0.25     # 半音
    vibrato_delay: float = 0.30     # 音開始後多久才抖
    sigma: float = 0.0              # 走音強度：每個音的偏差 sd = 0.3 × sigma 半音
    seed: int = 0


def make_curve(notes, score, cfg):
    rng = np.random.default_rng(cfg.seed)
    total = score.sec(max((n.end for n in notes), default=0))
    f0 = np.full(int(np.ceil(total / cfg.hop)) + 1, np.nan)
    prev = None             # (結束秒數, 音高)
    for n in notes:
        s, e = score.sec(n.start), score.sec(n.end)
        a, b = int(round(s / cfg.hop)), int(round(e / cfg.hop))
        t = np.arange(b - a) * cfg.hop
        pitch = n.pitch + rng.normal(0, 0.3 * cfg.sigma)
        y = np.full(b - a, pitch)
        if prev and s - prev[0] < 0.05 and cfg.glide_sec > 0:
            # 滑音最多 2 半音，pitch bend 才表現得出來
            y += np.clip(prev[1] - pitch, -2, 2) * np.exp(-t / (cfg.glide_sec / 3))
        depth = cfg.vibrato_depth * np.clip((t - cfg.vibrato_delay) / 0.2, 0, 1)
        y += depth * np.sin(2 * np.pi * cfg.vibrato_hz * t)
        f0[a:b] = y
        prev = (e, pitch)
    return F0Curve(cfg.hop, f0)


def save_csv(path, curve):
    with open(path, "w") as f:
        f.write("time,f0_hz,voiced\n")
        for k, hz in enumerate(curve.hz):
            ok = bool(np.isfinite(hz))
            f.write(f"{k * curve.hop:.3f},{hz if ok else 0:.3f},{int(ok)}\n")
