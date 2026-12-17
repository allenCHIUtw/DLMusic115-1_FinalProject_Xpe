"""把單段錄音或人聲曲線放入既有的連續遮罩，不存取待補旋律。"""
import numpy as np
import torch

from dataloader.hum_degrade_v3 import hum_features, quantize_f0
from dataloader.humtrans_v3 import VOICED_TH, SR, HOP, load_audio, midi_grid
from dataloader.POPloader_v3 import STEPS_PER_BEAT
from experiments.melody_input.trackers import THRESHOLDS, track


def recording_features(wav, method="pyin"):
    # 外部錄音可能同名，避免使用 HumTrans 以檔名為索引的快取。
    import librosa
    y = load_audio(wav)
    if method == "crepe":
        from analysis.hum_f0 import extract_f0
        hz, confidence, hop = extract_f0(wav, "cpu", hop=HOP / SR, fmin=65., fmax=1000.)
    else:
        hz, confidence, hop = track(y, method)
    onsets = librosa.onset.onset_detect(y=y, sr=SR, hop_length=HOP, units="time")
    return dict(f0=hz.astype(np.float32), voiced_prob=np.nan_to_num(confidence).astype(np.float32),
                hop=hop, onsets=np.asarray(onsets, np.float32))


def voiced_features(f, method, threshold=None):
    """將各模型自己的信心量尺轉成 Demo 可以直接切格的有聲判定。"""
    cutoff = THRESHOLDS[method] if threshold is None else threshold
    hz = f["f0"]
    v = (f["voiced_prob"] > cutoff) & np.isfinite(hz) & (hz > 0)
    if method not in ("pyin", "crepe"):
        v &= (hz >= 65) & (hz <= 1000)
    return dict(f, voiced_prob=v)


def audio_frames(wav, method="pyin", threshold=None):
    f = voiced_features(recording_features(wav, method), method, threshold)
    hz = f["f0"].astype(float)
    v = f["voiced_prob"]
    pitch = np.full(len(hz), np.nan)
    pitch[v] = 69 + 12 * np.log2(hz[v] / 440)
    return np.arange(len(hz)) * f["hop"], pitch, f["onsets"]


def estimate_bpm(onsets):
    """沿用 align_calib 的 50–125 BPM 梳狀相位估計，僅適合接近固定速度的哼唱。"""
    if len(onsets) < 5:
        raise ValueError("起音不足，請用 --bpm 提供速度")
    bpms = np.exp(np.arange(np.log(50), np.log(125), 0.004))
    phase = 2j * np.pi * np.asarray(onsets)[None] * (bpms[:, None] / 60)
    def strength(k):
        return np.abs(np.exp(k * phase).mean(1))
    score = strength(4) + strength(2) + .5 * strength(1) - .05 * (np.log(bpms / 95) / .22) ** 2
    return float(bpms[score.argmax()])


def calibrate(pairs, method="pyin", threshold=None):
    """校正用的已知旋律須與待補片段分開。正值表示錄音較晚。"""
    from analysis.hum_f0 import best_lag
    delays = []
    for wav, mid in pairs:
        times, pitch, _ = audio_frames(wav, method, threshold)
        notes, _, _ = midi_grid(mid)
        if not notes or np.isfinite(pitch).sum() < 10:
            raise ValueError(f"校正片段沒有足夠的有聲資料或音符：{wav}")
        delays.append(float(best_lag(times, pitch, np.isfinite(pitch), notes, 1.5, times[1])))
    return float(np.median(delays))


def time_grid(steps, bpm, offset=0.0):
    if not np.isfinite(bpm) or bpm <= 0 or not np.isfinite(offset):
        raise ValueError("速度須為正數，時間位移須為有限秒數")
    return offset + np.arange(steps + 1) * 60 / (bpm * STEPS_PER_BEAT)


def condition(mask, frames, edges, snap=False):
    """單筆 (T,) mask → (T,3) float32，遮罩外固定為零。"""
    times, pitch, onsets = frames
    if mask.ndim != 1 or mask.dtype != torch.bool:
        raise ValueError("需要一維布林遮罩")
    ids = mask.nonzero(as_tuple=True)[0]
    if not len(ids) or (ids.diff() != 1).any():
        raise ValueError("需要一段連續的布林遮罩")
    if len(edges) != len(ids) + 1 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("時間格點數量或順序錯誤")
    p, o = quantize_f0(np.nan_to_num(pitch), np.isfinite(pitch), times, edges, onset_times=onsets)
    return pack_condition(mask, p, o, snap)


def pack_condition(mask, p, o, snap=False):
    """與 demo_v3.add_recording 共用的特徵格式，輸入已對齊時不再切格或加延遲。"""
    if not np.isfinite(p).any():
        raise ValueError("遮罩內無有效音高，請檢查起點、速度與錄音")
    hum = torch.zeros((len(mask), 3), device=mask.device)
    hum[mask] = torch.from_numpy(hum_features(p, o)).to(mask.device)
    if snap:
        # 同 hum_snap 的單段版本。只用提示本身估音準，偶數格採較低的中位數。
        v = hum[:, 1] > 0
        rel = hum[v, 0]
        phase = 2 * torch.pi * rel
        offset = torch.atan2(phase.sin().sum(), phase.cos().sum()) / (2 * torch.pi)
        rounded = (rel - offset).round()
        hum[v, 0] = rounded - rounded.median()
    return hum
