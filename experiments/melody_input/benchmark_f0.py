"""HumTrans VALID 配對比較，沿用本機 demo_v3 的 cal5 對齊與同一個遮罩。

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/melody_input/benchmark_f0.py
需要 dataloader/hum_calib.py、校正表和模型。權重位置見 trackers.py。
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import librosa
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dataloader.hum_calib import lag_for, quantize_window
from dataloader.humtrans_v3 import clean_grid, list_pairs, load_audio, midi_grid
from dataloader.POPloader_v3 import MASK_ID, MEL, STEPS_PER_BAR
from experiments.melody_input.frontend import pack_condition
from experiments.melody_input.trackers import THRESHOLDS, track
from Models.hum_chord_transformer_v3 import load_model


def clips(args):
    grouped = {}
    for name, wav, mid in list_pairs(args.root, "VALID"):
        grouped.setdefault(name.split("_")[1], []).append((name, wav, mid))
    rng = np.random.default_rng(0)
    calib = json.loads(args.calibration.read_text())
    for song in sorted(grouped):
        pool = grouped[song]
        singers = sorted({n.split("_")[0] for n, _, _ in pool})
        for singer in rng.choice(singers, args.per_song, replace=False):
            choices = [row for row in pool if row[0].split("_")[0] == singer]
            name, wav, mid = choices[rng.integers(len(choices))]
            lag, known = lag_for(singer, calib)
            if not known:
                raise ValueError(f"缺少 {singer} 延遲")
            _, tokens, edges = midi_grid(mid)
            bars = min(8, len(tokens) // STEPS_PER_BAR)
            a = (bars - 2) // 2 * STEPS_PER_BAR
            b = a + 2 * STEPS_PER_BAR
            step = float(np.median(np.diff(edges)))
            start = edges[a] + lag
            y = load_audio(wav)
            lo = max(0, int(np.floor((start - .4) * 100)) * 160)
            hi = int(np.ceil((start + 32 * step + .4) * 16000))
            y = np.ascontiguousarray(y[lo:hi])
            onsets = librosa.onset.onset_detect(y=y, sr=16000, hop_length=160, units="time")
            x = torch.tensor(MASK_ID).repeat(128, 1)
            x[:min(128, len(tokens)), MEL] = torch.from_numpy(tokens[:128])
            mask = torch.zeros(128, dtype=torch.bool)
            mask[a:b] = True
            target = x[mask, MEL]
            x[mask] = torch.tensor(MASK_ID)
            p, o = clean_grid(tokens)
            yield dict(name=name, y=y, start=start-lo/16000, step=step, onsets=onsets,
                       pitch=p[a:b], onset=o[a:b], x=x, mask=mask, target=target)


def measure(name, data):
    track(data[0]["y"][:16000], name)  # 排除載入和首次編譯
    durations, hints, rows = [], [], []
    for c in data:
        ts = perf_counter()
        hz, prob, hop = track(c["y"], name)
        durations.append(perf_counter() - ts)
        # 各後端的 confidence 尺度不同，先做各自的有聲判定，再交給同一個 Demo 切格。
        voiced = (prob > THRESHOLDS[name]) & (hz >= 65) & (hz <= 1000)
        f = dict(f0=hz, voiced_prob=voiced, hop=hop, onsets=c["onsets"])
        p, o = quantize_window(f, c["start"], c["step"], 32)
        ref, onset = c["pitch"], c["onset"]
        both = np.isfinite(p) & np.isfinite(ref)
        # 只在計分時消去整段移調，模型永遠看不到目標值。
        delta = (p-ref)[both]
        good = int((np.abs(delta - np.rint(np.median(delta))) <= .5).sum()) if len(delta) else 0
        rows.append([good, np.isfinite(ref).sum(), both.sum(), np.isfinite(p).sum(),
                     (o & onset).sum(), o.sum(), onset.sum()])
        hints.append(pack_condition(c["mask"], p, o) if np.isfinite(p).any() else torch.zeros(128, 3))
    hits, ref_n, both_n, pred_n, tp, pred_o, ref_o = np.sum(rows, axis=0)
    metrics = dict(ms_per_second=1000 * sum(durations) / sum(len(c["y"])/16000 for c in data),
                   pitch_match=hits/ref_n, voiced_f1=2*both_n/(ref_n+pred_n),
                   onset_f1=2*tp/(pred_o+ref_o), threshold=THRESHOLDS[name])
    return metrics, torch.stack(hints)


@torch.inference_mode()
def losses(model, data, hints):
    result = []
    for i in range(0, len(data), 16):
        batch = data[i:i+16]
        x, mask, y = [torch.stack([c[k] for c in batch]) for k in ("x", "mask", "target")]
        off = torch.zeros(len(x), dtype=torch.bool)
        chord = torch.zeros(len(x), 8, 4, dtype=torch.long)
        logits = model(x, mask, chord, hints[i:i+16], off, ~off, select=mask)[MEL]
        nll = torch.nn.functional.cross_entropy(logits, y.flatten(), reduction="none")
        result.extend(nll.view(len(x), -1).mean(1).tolist())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "data/HumTrans_full")
    parser.add_argument("--calibration", type=Path, default=ROOT / "runs/align_calib/calib.json")
    parser.add_argument("--model", type=Path, default=ROOT / "runs/clean_c/models/a_c_s0")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/melody_input/f0_valid.json")
    parser.add_argument("--per-song", type=int, default=2)
    parser.add_argument("--methods", nargs="+", default=["swift", "basic-pitch", "rmvpe", "crepe-tiny", "pyin"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = list(clips(args))
    model, _ = load_model(args.model)
    result = dict(model=args.model.name, recordings=[c["name"] for c in data], scores={}, nll_per_clip={})
    print(len(data), "clips", sum(len(c["y"])/16000 for c in data), "s", flush=True)
    for name in args.methods:
        metrics, hints = measure(name, data)
        values = losses(model, data, hints)
        metrics["melody_nll"] = float(np.mean(values))
        result["scores"][name] = metrics
        result["nll_per_clip"][name] = values
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(result, indent=2))
        print(name, metrics, flush=True)
