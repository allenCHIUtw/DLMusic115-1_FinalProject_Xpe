"""歌聲合成：SoulX-Singer（Apache-2.0），先執行 setup_soulx.sh 安裝。

每個人聲聲部切成樂句，連同 F0 曲線與哼唱音節交給模型；滑音、抖音、走音都來自 F0Curve。
伴奏仍由 timidity 發聲，最後混在一起。音色來自 assets/singers/ 的參考歌聲（VocalSet，CC BY 4.0）。
"""
import atexit
import json
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from ..io_score import write_midi
from ..types import Score
from . import timidity
from .base import RenderJob

ROOT = Path(__file__).resolve().parents[2]
# 模型與環境約 10 GB，不必每份程式都裝：依序找 SOULX_HOME、本資料夾、主專案旁邊的 score2vocal/
HOME = Path(os.environ["SOULX_HOME"]) if os.environ.get("SOULX_HOME") else next(
    (d for d in (ROOT, ROOT.parents[1] / "score2vocal") if (d / "models/soulx/model.pt").exists()), ROOT)
PYTHON = HOME / ".venv-soulx/bin/python"
REPO = HOME / "third_party/SoulX-Singer"
MODEL = HOME / "models/soulx/model.pt"
SINGERS = ROOT / "assets/singers"
FPS = 50                # 模型的 F0：24000 / 480
SR = 44100
PAD = 0.3               # 每段前後的靜音
MAX_SEG = 15.0          # 樂句湊到大約這個長度再一起合成，前後句的音色比較一致
ACC_DB = -6.0           # 伴奏相對人聲的音量（有聲部分的 RMS）
SYLLABLES = {"la": "zh_la1", "lu": "zh_lu1", "wu": "zh_wu1", "a": "zh_a1", "du": "zh_du1", "hm": "en_HH-M"}


def segments(notes, curve, score, syllable):
    """notes → [{start 秒, meta}]，meta 是 SoulX-Singer 的輸入格式。"""
    timed = [(score.sec(n.start), score.sec(n.end), n.pitch) for n in notes]
    groups = []
    for t in timed:
        if groups and (t[0] - groups[-1][-1][1] < 0.2 or t[1] - groups[-1][0][0] <= MAX_SEG):
            groups[-1].append(t)
        else:
            groups.append([t])
    out = []
    for g in groups:
        start = max(0.0, g[0][0] - PAD)
        items, now = [], start
        for s, e, p in g:
            if s - now > 0.02:
                items.append(("<SP>", s - now, 0, 1))
                now = s
            items.append((SYLLABLES[syllable], e - now, p, 2))
            now = e
        items.append(("<SP>", PAD, 0, 1))
        n = int(round((now + PAD - start) * FPS))
        k = np.round((start + np.arange(n) / FPS) / curve.hop).astype(int)
        hz = np.where(k < len(curve.midi), curve.hz[np.minimum(k, len(curve.midi) - 1)], np.nan)
        cols = list(zip(*items))
        out.append({"start": start, "meta": {
            "phoneme": " ".join(cols[0]), "duration": " ".join(f"{d:.4f}" for d in cols[1]),
            "note_pitch": " ".join(map(str, cols[2])), "note_type": " ".join(map(str, cols[3])),
            "f0": " ".join(f"{h:.1f}" for h in np.nan_to_num(hz))}})
    return out


_worker = None


def _synth(spec):
    """把一份工作交給 worker。worker 只載入一次模型，之後重複使用，到程式結束才關閉（約占 3–4 GB 顯示記憶體）。"""
    global _worker
    if _worker is None or _worker[0].poll() is not None:
        log = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
        p = subprocess.Popen([str(PYTHON), str(Path(__file__).with_name("soulx_worker.py"))], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=log, text=True, env={**os.environ, "PYTHONNOUSERSITE": "1"})
        _worker = p, log
        atexit.register(_stop, p)
    p, log = _worker
    try:
        p.stdin.write(f"{spec}\n")
        p.stdin.flush()
        ok = any(line == "SOULX_DONE\n" for line in iter(p.stdout.readline, ""))      # 其他輸出略過；EOF 代表 worker 掛了
    except BrokenPipeError:
        ok = False
    if not ok:
        p.wait()
        log.seek(0)
        raise RuntimeError("SoulX-Singer 失敗：\n" + log.read()[-1500:])


def _stop(p):
    if p.poll() is None:
        p.stdin.close()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()


def render(job, wav):
    for p in (PYTHON, REPO, MODEL):
        if not p.exists():
            raise RuntimeError(f"找不到 {p}；先執行 ./setup_soulx.sh")
    score, parts = job.score, job.score.parts
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        tracks = []
        for i, curve in job.curves.items():
            singer = job.options.get("singer") or ("male" if parts[i].name in ("tenor", "bass") else "female")
            length = score.sec(max(n.end for n in parts[i].notes)) + PAD
            tracks.append((singer, {"wav": str(d / f"{i}.wav"), "length": length,
                                    "segments": segments(parts[i].notes, curve, score, job.options.get("syllable", "lu"))}))
        for singer in sorted({s for s, _ in tracks}):
            if not (SINGERS / f"{singer}.wav").exists() or not (SINGERS / f"{singer}.json").exists():
                raise RuntimeError(f"缺少參考歌聲 {SINGERS}/{singer}.wav、.json；見該資料夾的 README")
            spec = d / f"{singer}.json"
            spec.write_text(json.dumps({
                "repo": str(REPO), "model": str(MODEL), "prompt_wav": str(SINGERS / f"{singer}.wav"),
                "prompt_meta": str(SINGERS / f"{singer}.json"), "seed": 0, "steps": 32,
                "tracks": [t for s, t in tracks if s == singer]}), encoding="utf-8")
            _synth(spec)
        vocal = _sum([_norm(_read_float(d / f"{i}.wav")) for i in job.curves])
        rest = [p for i, p in enumerate(parts) if i not in job.curves]
        if rest:
            acc = Score(rest, score.tempos, score.meters)
            mid = write_midi(d / "acc.mid", acc)
            timidity.render(RenderJob(acc, {}, mid, mid), d / "acc.wav")
            vocal = _sum([vocal, _norm(_read_int16(d / "acc.wav")) * 10 ** (ACC_DB / 20)])
    vocal = vocal * min(1.0, 0.95 / max(np.abs(vocal).max(), 1e-9))
    with wave.open(str(wav), "wb") as w:
        w.setparams((vocal.shape[1], 2, SR, 0, "NONE", ""))
        w.writeframes((vocal * 32767).astype("<i2").tobytes())


def _read_float(path):
    """worker 寫的 32-bit float 單聲道 WAV（標準庫 wave 不支援），回傳 (N, 2)。"""
    raw = Path(path).read_bytes()
    at = raw.index(b"data")
    size = int.from_bytes(raw[at + 4:at + 8], "little")
    return np.repeat(np.frombuffer(raw[at + 8:at + 8 + size], "<f4")[:, None], 2, axis=1)


def _read_int16(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels()) / 32768


def _norm(x, rms=0.1):
    """依有聲部分（整段 RMS 的 10% 以上）的 RMS 調整音量。"""
    frames = x[:len(x) // 1024 * 1024].reshape(-1, 1024 * x.shape[1])
    e = np.sqrt((frames ** 2).mean(1))
    loud = e[e > 0.1 * np.sqrt((x ** 2).mean())]
    return x * (rms / max(np.sqrt((loud ** 2).mean()), 1e-9)) if len(loud) else x


def _sum(tracks):
    out = np.zeros((max(map(len, tracks)), 2))
    for t in tracks:
        out[:len(t)] += t
    return out
