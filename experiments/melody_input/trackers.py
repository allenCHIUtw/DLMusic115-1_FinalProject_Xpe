"""單音哼唱候選。輸入 16 kHz 單聲道 float32，回傳 Hz、信心值、每幀秒數。"""
from functools import lru_cache
import os
from pathlib import Path
import sys

import numpy as np

ASSETS = Path(__file__).resolve().parents[2] / "runs/melody_input"
THRESHOLDS = {"pyin": .25, "crepe": .25, "crepe-tiny": .25, "swift": .5,
              "rmvpe": .03, "basic-pitch": .3}


@lru_cache
def swift():
    if (ASSETS / "deps/swift_f0").is_dir():
        sys.path.insert(0, str(ASSETS / "deps"))
    from swift_f0 import SwiftF0
    return SwiftF0(threads=1, spin=False)


@lru_cache
def session(name):
    import onnxruntime as ort
    path = Path(os.environ.get("RMVPE_ONNX", ASSETS / "rmvpe.onnx") if name == "rmvpe"
                else os.environ.get("BASIC_PITCH_ONNX", ASSETS / "nmp.onnx"))
    if not path.is_file():
        raise FileNotFoundError(f"{name} 缺少權重 {path}，請設定 RMVPE_ONNX 或 BASIC_PITCH_ONNX")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def decode(salience):
    # CREPE / RMVPE 的 360 格每格 20 cents，取峰值附近 9 格的加權平均。
    center = salience.argmax(1)
    bins = center[:, None] + np.arange(-4, 5)
    weights = np.take_along_axis(salience, bins.clip(0, 359), 1)
    weights[(bins < 0) | (bins >= 360)] = 0
    peak = (weights * bins).sum(1) / np.maximum(weights.sum(1), 1e-9)
    return 10 * 2 ** ((1997.3794084376191 + 20 * peak) / 1200), salience.max(1), .01


def basic_pitch(y):
    """按 Spotify ICASSP 2022 模型的滑窗移除重疊，取每幀最強 contour 作單音估計。"""
    import soxr
    model = session("basic-pitch")
    signal = soxr.resample(y, 16000, 22050)
    # 每個 43844 樣本的視窗輸出 172 幀，頭尾各捨棄 15 幀。
    window, stride = 43844, 43844 - 30 * 256
    samples = np.pad(signal, (15 * 256, window))
    outputs = []
    for a in range(0, len(signal), stride):
        part = samples[None, a:a+window, None]
        contour, = model.run(["StatefulPartitionedCall:0"], {model.get_inputs()[0].name: part})
        outputs.append(contour[0, 15:-15])
    hop = stride / (142 * 22050)
    scores = np.concatenate(outputs)[:int(np.ceil(len(y) / (16000 * hop)))]
    pitch = 27.5 * 2 ** (scores.argmax(1) / 36)
    return pitch, scores.max(1), hop


def track(y, name):
    if name == "swift":
        result = swift().detect(y, 16000, fmin=65., fmax=1000.)
        return result.pitch_hz, result.confidence, .016
    if name == "rmvpe":
        salience, = session(name).run(None, {"audio": y[None]})
        return decode(salience[0])
    if name == "crepe-tiny":
        import torch
        from analysis.hum_f0 import load_crepe
        crepe = load_crepe()
        with torch.inference_mode():
            frames = crepe.preprocess(torch.from_numpy(y)[None], 16000, 160, batch_size=128)
            pred = torch.cat([crepe.infer(f, "tiny") for f in frames]).numpy()
        return decode(pred)
    if name == "basic-pitch":
        return basic_pitch(y)
    if name == "pyin":
        import librosa
        hz, _, prob = librosa.pyin(y, fmin=65., fmax=1000., sr=16000, frame_length=1024,
                                   hop_length=160, fill_na=None)
        return hz, prob, .01
    raise ValueError(name)
