"""加速的 pYIN：只換掉 librosa 的 Viterbi 內圈，輸出與標準版逐位元相同（--check 驗證），寫進同一個 f0 快取。

轉移矩陣在窄帶外全是常數 log(tiny)，所以每個目標狀態只要比「窄帶內最大值」和「全域最大值 + 常數」；
同分時取索引較小者，和 np.argmax 一致。

    python fast_f0.py --check 80       # 與 ~/.cache/hum_f0_v3 既有結果比對（不寫檔）
    python fast_f0.py --run --jobs 5   # 抽 TRAIN、VALID；邊下載邊抽，直到全部完成
"""
import argparse, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import librosa, librosa.sequence as seq, numba, numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import dataloader.humtrans_v3 as H


@numba.njit(cache=True)
def _core(lp, lt, init, lo, hi, c):
    T, S = lp.shape
    val = lp[0] + init; new = np.empty(S)
    ptr = np.zeros((T, S), np.uint16); state = np.zeros(T, np.uint16)
    for t in range(1, T):
        g = 0
        for i in range(1, S):
            if val[i] > val[g]: g = i
        for j in range(S):
            best, arg = -np.inf, S
            for b in range(2):
                for i in range(lo[j, b], hi[j, b]):
                    v = val[i] + lt[j, i]
                    if v > best: best, arg = v, i
            v = val[g] + c
            if v > best or (v == best and g < arg): best, arg = v, g
            ptr[t, j] = arg; new[j] = lp[t, j] + best
        val, new = new, val
    s = 0
    for i in range(1, S):
        if val[i] > val[s]: s = i
    state[-1] = s
    for t in range(T - 2, -1, -1): state[t] = ptr[t + 1, state[t + 1]]
    return state, val[s]


_bands = {}
def fast(lp, log_trans, init):
    S = len(log_trans); h = S // 2
    if S not in _bands:
        lt = np.ascontiguousarray(log_trans.T); c = lt.min(); lo = np.zeros((S, 2), np.int64); hi = lo.copy()
        for j in range(S):
            for b in range(2):
                k = np.flatnonzero(lt[j, b * h:(b + 1) * h] > c)
                if len(k): lo[j, b], hi[j, b] = b * h + k[0], b * h + k[-1] + 1
        out = np.ones((S, S), bool)
        for j in range(S):
            for b in range(2): out[j, lo[j, b]:hi[j, b]] = False
        assert (lt[out] == c).all()
        _bands[S] = (lt, lo, hi, c)
    lt, lo, hi, c = _bands[S]
    st, v = _core(np.ascontiguousarray(lp), lt, init, lo, hi, c)
    return st, np.array([v])


seq._viterbi = fast


def check(stem_wav):
    stem, wav = stem_wav
    ref = np.load(Path.home() / ".cache/hum_f0_v3/pyin" / f"{stem}.npz")
    H.F0_CACHE = Path(tempfile.mkdtemp())
    new = H.extract_f0(wav)
    return stem, all(np.array_equal(ref[k], new[k], equal_nan=True) for k in ("f0", "voiced_prob", "onsets"))


def run(w):
    try: H.extract_f0(w); return None
    except Exception as e: return f"{w.stem}: {e!r}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--check", type=int); ap.add_argument("--run", action="store_true")
    ap.add_argument("--jobs", type=int, default=5); a = ap.parse_args()
    cache = H.F0_CACHE / "pyin"
    if a.check:
        have = sorted(cache.glob("*.npz")); pick = have[::max(1, len(have) // a.check)][:a.check]
        t = time.time()
        with ProcessPoolExecutor(a.jobs) as ex:
            r = list(ex.map(check, [(p.stem, H.HUMTRANS_ROOT / "wav_data_sync_with_midi" / f"{p.stem}.wav") for p in pick]))
        bad = [s for s, ok in r if not ok]
        print(f"{len(r)} 段，逐位元相同 {len(r)-len(bad)}，不同 {bad[:5]}；{(time.time()-t)*a.jobs/len(r):.2f} 秒/段/程序"); sys.exit(bool(bad))
    if a.run:
        import json
        keys = json.loads((H.HUMTRANS_ROOT / "train_valid_test_keys.json").read_text()); want = set(keys["TRAIN"] + keys["VALID"])
        wavs = H.HUMTRANS_ROOT / "wav_data_sync_with_midi"; failed, t, n = [], time.time(), 0
        with ProcessPoolExecutor(a.jobs) as ex:
            idle = 0
            while True:
                done = {p.stem for p in cache.glob("*.npz")}; bad = {f.split(":")[0] for f in failed}
                todo = [w for w in sorted(wavs.glob("*.wav")) if w.stem in want and w.stem not in done and w.stem not in bad]
                left = len([k for k in want if k not in done])
                print(f"{time.time()-t:.0f}s 已完成 {len(want)-left}/{len(want)}，這批 {len(todo)}", flush=True)
                if not todo:
                    idle += 1
                    if left <= len(bad) or idle > 10: break
                    time.sleep(60); continue
                idle = 0
                failed += [e for e in ex.map(run, todo, chunksize=8) if e]
        print("f0 完成，失敗", len(failed), failed[:5])
