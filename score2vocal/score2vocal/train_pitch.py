"""以 HumTrans 配對 MIDI 和真人 pYIN 快取學習音高銜接。僅讀 TRAIN 和 VALID。"""
import argparse
import json
from pathlib import Path

import numpy as np

from .expression import ExpressionConfig, make_curve
from .io_score import read_score
from .select_part import make_mono
from .vocal_pitch import design, predict


def paired(root, cache, key, lag, evaluate):
    score = read_score(root / "midi_data" / f"{key}.mid")
    notes = make_mono([n for part in score.parts if not part.is_drum for n in part.notes])
    config = ExpressionConfig()
    _, frames, pitch, x = design(notes, score, config.hop)
    with np.load(cache / f"{key}.npz") as z:
        hz, prob, hop = z["f0"], z["voiced_prob"], float(z["hop"])
    # 僅在讀真人錄音的標註時校正，合成模型無延遲輸入。
    idx = np.rint((frames * config.hop + lag) / hop).astype(int)
    valid = (idx >= 0) & (idx < len(hz))
    idx = idx.clip(0, len(hz)-1)
    valid &= (prob[idx] > .25) & np.isfinite(hz[idx]) & (hz[idx] > 0)
    if valid.sum() < 10:
        return None
    error = 69 + 12 * np.log2(hz[idx[valid]] / 440.) - pitch[valid]
    # 消除整段自選的調與調音偏差，保留音符內與音符間的變化。
    error -= np.median(error)
    if evaluate:
        rules = make_curve(notes, score, config).midi[frames[valid]] - pitch[valid]
        return x[valid], error, rules
    # 每 40ms 取樣一次，減少同一持續音的相鄰幀與記憶體需求。
    return x[valid][::4].astype(np.float32), error[::4].astype(np.float32)


def fit(x, y):
    """Huber 迭代加權最小平方法，降低八度錯誤與錯拍對銜接曲線的影響。"""
    weights = np.zeros(x.shape[1], dtype=np.float32)
    for _ in range(8):
        influence = .5 / np.maximum(.5, np.abs(y - x @ weights))
        weighted = x.T * influence
        weights = np.linalg.solve(weighted @ x + np.eye(x.shape[1]) * .01,
                                  weighted @ y).astype(np.float32)
    return weights


def train(root, cache, calibration, out, limit=None):
    keys = json.loads((root / "train_valid_test_keys.json").read_text())
    calib = json.loads(calibration.read_text())
    delays = {k: float(np.median(v[:5])) for k, v in calib.items() if len(v) >= 5}
    songs = lambda split: {k.split("_")[1] for k in keys[split]}
    if songs("TRAIN") & songs("VALID"):
        raise ValueError("TRAIN 和 VALID 的歌曲重疊")

    def rows(split):
        names = keys[split]
        if limit:
            names = np.random.default_rng(0).choice(names, min(limit, len(names)), replace=False)
        for i, k in enumerate(names, 1):
            row = paired(root, cache, k, delays[k.split("_")[0]], split == "VALID")
            if row is not None:
                yield row
            if i % 2000 == 0:
                print(split, i, flush=True)

    data = list(rows("TRAIN"))
    x, y = map(np.concatenate, zip(*data))
    count = len(data)
    del data
    weights = fit(x, y)
    summary = {"train_clips": count, "train_frames": len(y), "parameters": len(weights)}
    del x, y
    errors = []
    for x, y, rules in rows("VALID"):
        errors.append([np.abs(y - pred).mean() * 100 for pred in (0., rules, predict(x, weights))])
    scores = dict(zip(("straight", "rules", "trained"), np.mean(errors, axis=0).tolist()))
    summary.update(valid_clips=len(errors), mean_clip_mae_cents=scores)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = dict(version=1, weights=weights.tolist())
    (out / "pitch.json").write_text(json.dumps(checkpoint, indent=2))
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "data/HumTrans_full")
    p.add_argument("--cache", type=Path, default=Path.home() / ".cache/hum_f0_v3/pyin")
    p.add_argument("--calibration", type=Path, required=True, help="TRAIN 的個人錄音延遲 JSON")
    p.add_argument("--out", type=Path, default=Path("outputs/task2/model"))
    p.add_argument("--limit", type=int, help="每個 split 抽樣數，供小規模試跑")
    train(**vars(p.parse_args()))
