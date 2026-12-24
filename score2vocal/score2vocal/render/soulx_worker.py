"""在 .venv-soulx 裡執行的 SoulX-Singer 推論（由 svs.py 呼叫，不要直接 import）。

從 stdin 逐行讀 job.json 的路徑，每完成一份就在 stdout 印一行 SOULX_DONE；模型只在第一份時載入。
job：{repo, model, prompt_wav, prompt_meta, seed, steps, tracks: [{wav, segments: [{start, meta}], length}]}
"""
import json
import sys

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

SR, OUT_SR = 24000, 44100


def load(job):
    sys.path.insert(0, job["repo"])
    from soulxsinger.models.soulxsinger import SoulXSinger
    from soulxsinger.utils.data_processor import DataProcessor
    from soulxsinger.utils.file_utils import load_config

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(job["repo"] + "/soulxsinger/config/soulxsinger.yaml")
    model = SoulXSinger(cfg)
    # weights_only：只讀權重，不執行 checkpoint 裡的 pickle 程式碼
    model.load_state_dict(torch.load(job["model"], map_location="cpu", weights_only=True)["state_dict"])
    model.to(device).eval()
    proc = DataProcessor(cfg.audio.hop_size, cfg.audio.sample_rate,
                         job["repo"] + "/soulxsinger/utils/phoneme/phone_set.json", device)
    return model, proc, cfg


def synth(job, model, proc, cfg):
    prompt = proc.process(json.load(open(job["prompt_meta"], encoding="utf-8")), job["prompt_wav"])
    for track in job["tracks"]:
        audio = np.zeros(int(track["length"] * SR) + SR, np.float32)
        for k, seg in enumerate(track["segments"]):
            torch.manual_seed(job["seed"] + k)
            with torch.no_grad():
                y = model.infer({"prompt": dict(prompt), "target": proc.process(seg["meta"])}, auto_shift=False,
                                pitch_shift=0, n_steps=job["steps"], cfg=cfg.infer.cfg, control="melody")
            y = y.squeeze().float().cpu().numpy()
            fade = min(len(y) // 2, int(0.01 * SR))
            y[:fade] *= np.linspace(0, 1, fade)
            y[-fade:] *= np.linspace(1, 0, fade)
            a = int(round(seg["start"] * SR))
            y = y[:len(audio) - a]
            audio[a:a + len(y)] += y
        sf.write(track["wav"], resample_poly(audio, OUT_SR // 300, SR // 300), OUT_SR, subtype="FLOAT")


def main():
    loaded = None
    for line in sys.stdin:
        job = json.load(open(line.strip(), encoding="utf-8"))
        loaded = loaded or load(job)
        synth(job, *loaded)
        print("SOULX_DONE", flush=True)


if __name__ == "__main__":
    main()
