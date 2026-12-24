"""HumTrans VALID 同曲配對。固定速度，比較零延遲／個人校正，各自開關半音吸附。

使用已建好的 HumTrans pYIN 快取及 align_calib 以 TRAIN 建立的每人延遲清單。
每段取前八小節內的中央兩小節，標註只提供時間格點、旋律前後文與評分目標。
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import cross_entropy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dataloader.humtrans_v3 import F0_CACHE, VOICED_TH, list_pairs, midi_grid
from dataloader.POPloader_v3 import MASK_ID, MEL, STEPS_PER_BAR
from experiments.melody_input.frontend import condition
from Models.hum_chord_transformer_v3 import load_model


def examples(root, calibration):
    size = 8 * STEPS_PER_BAR
    for name, _, mid in list_pairs(root, "VALID"):
        _, tokens, edges = midi_grid(mid)
        bars = min(8, len(tokens) // STEPS_PER_BAR)
        if bars < 3:
            continue
        start = (bars - 2) // 2 * STEPS_PER_BAR
        stop = start + 2 * STEPS_PER_BAR
        mask = torch.zeros(size, dtype=torch.bool)
        mask[start:stop] = True
        x = torch.tensor(MASK_ID).repeat(size, 1)
        x[:min(size, len(tokens)), MEL] = torch.from_numpy(tokens[:size])
        target = x[mask, MEL]
        x[mask] = torch.tensor(MASK_ID)
        with np.load(F0_CACHE / "pyin" / f"{name}.npz") as f:
            hz = f["f0"].astype(float)
            hz[(f["voiced_prob"] <= VOICED_TH) | (hz <= 0)] = np.nan
            frames = np.arange(len(hz)) * float(f["hop"]), 69 + 12 * np.log2(hz / 440), f["onsets"]
        delay = np.median(calibration[name.split("_")[0]][:5])
        hints = {}
        for key, d in [("zero", 0.), ("cal5", delay)]:
            for snap in (False, True):
                try:
                    h = condition(mask, frames, edges[start:stop+1] + d, snap)
                except ValueError as err:
                    if "無有效音高" not in str(err):
                        raise
                    h = torch.zeros(size, 3)
                hints[key + ("_snap" if snap else "")] = h
        yield x, mask, target, hints


@torch.inference_mode()
def score(model, data):
    sums = {}
    for j in range(0, len(data), 16):
        xs, masks, targets, hints = zip(*data[j:j+16])
        x, mask, y = torch.stack(xs), torch.stack(masks), torch.cat(targets)
        chord = torch.zeros(len(x), 8, 4, dtype=torch.long)
        off = torch.zeros(len(x), dtype=torch.bool)
        for key in ["nohum", *hints[0]]:
            h = torch.stack([d.get(key, d["zero"]) for d in hints])
            on = ~off if key != "nohum" else off
            logits = model(x, mask, chord, h, off, on, select=mask)[MEL]
            sums[key] = sums.get(key, 0.) + cross_entropy(logits, y, reduction="sum").item()
    return {k: round(v / (len(data) * 2 * STEPS_PER_BAR), 5) for k, v in sums.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--root", type=Path, default=Path.home() / "data/HumTrans_full")
    p.add_argument("--calibration", type=Path, default=ROOT / "runs/align_calib/calib.json")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = list(examples(args.root, json.loads(args.calibration.read_text())))
    if not data:
        p.error("沒有可用的 VALID 配對")
    result = {"n": len(data), "melody_nll": {}}
    for path in args.models:
        model, _ = load_model(path)
        result["melody_nll"][str(path)] = score(model, data)
        print(path, result["melody_nll"][str(path)], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
