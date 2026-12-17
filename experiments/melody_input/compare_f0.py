"""從 benchmark_f0.py 的 JSON 匯出指標與依歌曲重抽樣的配對 NLL 差異。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def compare(data, reference="pyin"):
    # 同首歌的兩位歌手一起抽樣。每首歌權重相同，正值代表 NLL 高於基準。
    songs = np.array([name.split("_")[1] for name in data["recordings"]])
    groups = [songs == song for song in np.unique(songs)]
    indices = np.random.default_rng(0).integers(len(groups), size=(10000, len(groups)))
    losses = data["nll_per_clip"]
    baseline = np.array(losses[reference])
    for method, scores in data["scores"].items():
        delta = np.array(losses[method]) - baseline
        paired = np.array([delta[group].mean() for group in groups])
        lo, hi = np.quantile(paired[indices].mean(axis=1), [.025, .975])
        yield dict(method=method, **scores, reference=reference,
                   song_mean_nll_delta=paired.mean(), ci95_low=lo, ci95_high=hi,
                   songs_with_lower_nll=int((paired < 0).sum()), songs=len(groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--reference", default="pyin")
    args = parser.parse_args()
    rows = list(compare(json.loads(args.result.read_text()), args.reference))
    output = args.result.with_name(f"{args.result.stem}_vs_{args.reference}.csv")
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output)
