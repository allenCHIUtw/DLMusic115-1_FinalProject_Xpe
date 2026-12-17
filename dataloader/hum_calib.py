"""每人延遲校正：估計一個人的哼唱比節拍固定晚幾秒，之後切 16 分格時扣掉。不需訓練，也不改模型。

為什麼需要：每個人（或錄音環境）的延遲不同，HumTrans 的 F02、M02 整批晚約 0.87 秒，其他人 0.05–0.28 秒
（experiments/align_calib/RESULTS.md）。

限制：同一首歌內延遲很穩（中位絕對差 0.01–0.03 秒），但 F02、M02 換一首（可能是換一次錄音）就會變，
所以校正要和正式哼唱在同一次錄音、用同一套設備做；換設備或隔天要重新校正。

校正：播放指定旋律的 MIDI，同時開始錄音，跟著哼；錄 5 段左右，取延遲的中位數。
    python dataloader/hum_calib.py --user me --mid tune.mid --wav take1.wav take2.wav take3.wav
    → 存到 runs/hum_calib.json；src/demo_v3.py 的 --hum-user me 會讀取
不同旋律時 --mid 給和 --wav 一樣多個檔案，依序配對。
"""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "analysis")) if p not in sys.path]
from dataloader.hum_degrade_v3 import quantize_f0  # noqa: E402
from dataloader.humtrans_v3 import VOICED_TH, extract_f0, midi_grid  # noqa: E402

USER_CALIB = ROOT / "runs" / "hum_calib.json"                       # 使用者自己的校正
HUMTRANS_CALIB = ROOT / "runs" / "align_calib" / "calib.json"       # HumTrans 歌手（由 TRAIN 算出）
DEFAULT_LAG = 0.18      # 沒有校正時：HumTrans TRAIN 的中位數
MAX_LAG = 1.5


def load_calib():
    """{名字: [每段錄音的延遲（秒）]}；同名時以使用者的校正為準。"""
    out = {}
    for path in (ROOT / "checkpoints/humtrans_calib.json", HUMTRANS_CALIB, USER_CALIB):
        if path.exists():
            out |= json.loads(path.read_text())
    return out


def lag_for(name, calib, n=5):
    """(延遲秒數, 有沒有校正過)；用前 n 段的中位數，沒校正過就用 DEFAULT_LAG。"""
    lags = calib.get(name)
    return (float(np.median(lags[:n])), True) if lags else (DEFAULT_LAG, False)


def recording_f0(wav):
    """使用者的錄音 -> extract_f0 的結果。extract_f0 只用檔名當快取的 key，重錄同名檔會讀到舊的，所以改用內容雜湊命名。"""
    wav = Path(wav).resolve()
    key = "user_" + hashlib.sha1(wav.read_bytes()).hexdigest()[:16]
    with tempfile.TemporaryDirectory() as d:
        link = Path(d) / f"{key}{wav.suffix}"
        link.symlink_to(wav)
        return extract_f0(link)


def curve(f):
    """extract_f0 的結果 -> (時間, MIDI 音高, 有聲)。"""
    from hum_f0 import hz_to_midi
    f0m = hz_to_midi(np.nan_to_num(f["f0"]))
    return np.arange(len(f0m)) * f["hop"], f0m, (f["voiced_prob"] > VOICED_TH) & np.isfinite(f0m)


def quantize_window(f, start, step, n_steps):
    """從第 start 秒起，每格 step 秒，切成 n_steps 格 -> (pitch, onset)。"""
    times, f0m, voiced = curve(f)
    edges = start + np.arange(-1, n_steps + 1) * step       # 多切前一格，第一格的起音才判斷得對
    pitch, onset = quantize_f0(np.nan_to_num(f0m), voiced, times, edges, onset_times=f["onsets"])
    return pitch[1:], onset[1:]


def measure_lag(wav, mid):
    """一段錄音比 MIDI 晚幾秒（假設錄音和 MIDI 同時開始）。"""
    from hum_f0 import best_lag
    notes = midi_grid(mid)[0]
    f = recording_f0(wav)
    times, f0m, voiced = curve(f)
    if not notes or voiced.sum() < 50:
        raise ValueError(f"{wav}：幾乎沒有錄到哼唱，或 {mid} 沒有音符")
    return best_lag(times, f0m, voiced, notes, MAX_LAG, f["hop"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--user", required=True, help="名字；demo_v3.py 的 --hum-user 用同一個")
    p.add_argument("--wav", type=Path, nargs="+", required=True)
    p.add_argument("--mid", type=Path, nargs="+", required=True, help="指定旋律；一個（全部共用）或和 --wav 一樣多")
    a = p.parse_args()
    mids = a.mid * len(a.wav) if len(a.mid) == 1 else a.mid
    if len(mids) != len(a.wav):
        p.error("--mid 要給一個，或和 --wav 一樣多")
    lags = []
    for wav, mid in zip(a.wav, mids):
        lags.append(round(measure_lag(wav, mid), 3))
        print(f"  {wav.name}：{lags[-1]:+.2f} 秒")
    lag = float(np.median(lags))
    if len(lags) < 3:
        print("注意：建議錄 5 段；只有一兩段時，其中一段估錯就會整個偏掉")
    if np.median(np.abs(np.array(lags) - lag)) > 0.1:
        print("注意：各段差距很大，可能是設備或開始時間不一致，建議在同一次錄音重錄")
    if abs(lag) > MAX_LAG - 0.05:
        print(f"注意：延遲到了搜尋上限 {MAX_LAG} 秒，結果不可靠")
    data = json.loads(USER_CALIB.read_text()) if USER_CALIB.exists() else {}
    data[a.user] = lags
    USER_CALIB.parent.mkdir(parents=True, exist_ok=True)
    USER_CALIB.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"{a.user} 的延遲：{lag:+.2f} 秒（{len(lags)} 段中位數）→ {USER_CALIB}")


if __name__ == "__main__":
    main()
