"""【V5A1】Xpe 版，從 115_1_DLmusic_Final_project_team15 的 dataloader/dynamic_humtrans.py 複製、獨立維護（說明見 README_v5A1.md）。

v5A1：Dynamic HumTrans 修正標註（Gupta et al., ANNPR 2024，arXiv 2410.05455）。

用途（v5A1 公式表）
    式 (19) Ablation A：誤差庫 𝔅 建在固定子集 S（|S| = 6,827）上，A0 = 原始 HumTrans 標註，A1 = Dynamic HumTrans 修正。
            兩組用同一子集、只差對齊；A0-full（13,080 段）另外量篩選效應。
    式 (14)(17) 真人哼唱評估：HumTrans TEST 中 Dynamic HumTrans 修正過的 440 段。

資料（本機沒有，要先下載；放到 DYN_HUMTRANS_ROOT，預設 ~/data/r14942135_private/DynamicHumTrans）
    git clone --depth 1 https://github.com/shubham-gupta-30/humming_transcription ~/data/r14942135_private/DynamicHumTrans
    需要的是 heurestic_filtered_onsets_offsets/filtered_{train,valid,test}.zip
    （論文 2.1 節：TRAIN 保留 6,827／13,080、TEST 保留 440／769）

格式：每段一個 {name}_onsets_offsets.txt，每行「onset offset」，單位是 44.1 kHz 音檔的取樣點
（依 repo 的 loader.py：秒 = 索引 / sample_rate）。可用環境變數 DYN_HUMTRANS_SCALE 覆寫「每個索引幾秒」。
註：舊版從 MIDI 起音推估比例（2.19e-5 秒/索引），比 1/44100 小 3.3%，造成 _dh 快取哼唱與音符錯位，已修正。
修正只改音符的起訖時間；音高沿用原始 MIDI（篩選條件就是音符數相同，所以逐一配對）。

    python dataloader/dynamic_humtrans_v5a1.py      # 檢查：各 split 段數、檔名能否對上 HumTrans、時間單位與殘差
"""
import argparse
import json
import os
import sys
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DH_ROOT = Path(os.environ.get("DYN_HUMTRANS_ROOT", "/home/r14942135/data/r14942135_private/DynamicHumTrans"))
ZIPS = {"TRAIN": "filtered_train.zip", "VALID": "filtered_valid.zip", "TEST": "filtered_test.zip"}
SUFFIX = "_onsets_offsets.txt"
SAMPLE_RATE = 44100        # HumTrans wav 與 Dynamic HumTrans constants.AUDIO_SAMPLE_RATE


def available(root=DH_ROOT):
    return all(_zip_path(s, root) is not None for s in ("TRAIN", "TEST"))


def _zip_path(split, root=DH_ROOT):
    root = Path(root)
    for c in (root / "heurestic_filtered_onsets_offsets" / ZIPS[split], root / ZIPS[split]):
        if c.exists():
            return c
    return None


@lru_cache(maxsize=None)
def load_split(split, root=str(DH_ROOT)):
    """{錄音名稱: (n, 2) float 陣列，原始單位的 onset、offset}"""
    path = _zip_path(split, root)
    if path is None:
        sys.exit(f"找不到 Dynamic HumTrans 的 {ZIPS[split]}（在 {root}）；下載方式見 dataloader/dynamic_humtrans_v5a1.py 開頭")
    out = {}
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            base = Path(info.filename).name
            if not base.endswith(SUFFIX):
                continue
            rows = [ln.split() for ln in z.read(info).decode().splitlines() if ln.strip()]
            out[base[:-len(SUFFIX)]] = np.array([[float(a), float(b)] for a, b, *_ in rows], float).reshape(-1, 2)
    if not out:
        sys.exit(f"{path} 裡沒有 *{SUFFIX}：格式和預期不同，請看一下 zip 內容（待確認）")
    return out


def subset_names(split, root=DH_ROOT):
    return set(load_split(split, str(root)))


def music_id(name):
    """HumTrans 命名 personID_musicID_segmentID_repetitionID[_U/D…] -> musicID"""
    return name.split("_")[1]


def infer_scale(n=300, root=DH_ROOT, verbose=False):
    """秒 = scale · 索引。索引是音檔取樣點：Dynamic HumTrans 的 loader.py 用 (onset + padding) / sample_rate 換成秒，
    constants.py 的 AUDIO_SAMPLE_RATE = 44100，HumTrans 的 wav 也都是 44.1 kHz，所以 scale = 1/44100。
    （舊版用「MIDI 起音 / 索引」的中位數去估，得到 2.19e-5，小了約 3.3%，越後面的音偏越多，已棄用。）
    可用環境變數 DYN_HUMTRANS_SCALE 覆寫。"""
    if "DYN_HUMTRANS_SCALE" in os.environ:
        return float(os.environ["DYN_HUMTRANS_SCALE"])
    scale = 1.0 / SAMPLE_RATE
    if verbose:
        print(f"  時間單位：音檔取樣點，scale = 1/{SAMPLE_RATE}（依 Dynamic HumTrans 的 loader.py / constants.py）")
    return scale


def dh_notes(name, midi_notes, split, scale, root=DH_ROOT):
    """修正後的音符 [(on 秒, off 秒, pitch)]；不在子集或音符數對不上時回傳 None。"""
    idx = load_split(split, str(root)).get(name)
    if idx is None or len(idx) != len(midi_notes):
        return None
    return [(float(a) * scale, float(max(b, a + 1e-3)) * scale, int(p))
            for (a, b), (_, _, p) in zip(idx, midi_notes)]


def _check():
    from dataloader.humtrans_audio_v5a1 import HUMTRANS_ROOT, midi_grid
    keys = json.loads((Path(HUMTRANS_ROOT) / "train_valid_test_keys.json").read_text())
    print(f"Dynamic HumTrans：{DH_ROOT}")
    for split in ("TRAIN", "VALID", "TEST"):
        if _zip_path(split) is None:
            print(f"  {split}: 沒有 {ZIPS[split]}")
            continue
        names = subset_names(split)
        inside = len(names & set(keys[split]))
        print(f"  {split}: {len(names)} 段（論文：TRAIN 6,827、TEST 440），其中 {inside} 段是官方 {split} 的錄音")
    scale = infer_scale(verbose=True)
    dh = load_split("TRAIN", str(DH_ROOT))
    res, mism = [], 0
    names = sorted(dh)[:300]
    for name in names:
        notes = midi_grid(Path(HUMTRANS_ROOT) / "midi_data" / f"{name}.mid")[0]
        fixed = dh_notes(name, notes, "TRAIN", scale)
        if fixed is None:
            mism += 1
            continue
        res += [f[0] - n[0] for f, n in zip(fixed, notes)]
    res = np.abs(np.array(res))
    print(f"  修正後起音 − 原始 MIDI 起音：中位 {np.median(res) * 1000:.0f} ms，90% {np.percentile(res, 90) * 1000:.0f} ms；"
          f"音符數對不上 {mism}/{len(names)} 段")
    print("  HumTrans MIDI 本身和音檔有約 0.2–0.3 s 的整體位移（orig 對齊的 lag 搜尋也找到這個量級），所以差值在數百 ms 屬正常；"
          "若是秒級或隨時間變大，代表單位錯了，請設 DYN_HUMTRANS_SCALE")
    test = subset_names("TEST") if _zip_path("TEST") else set()
    train_music = {music_id(n) for n in subset_names("TRAIN")}
    print(f"  TEST 子集與 TRAIN 子集同曲（musicID 相同）的錄音：{sum(music_id(n) in train_music for n in test)} 段")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    _check()
