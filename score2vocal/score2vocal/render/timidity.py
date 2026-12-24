"""TiMidity++ ＋ SoundFont：支援 pitch bend，聽得到滑音、抖音和走音。音色是 GM 的 Voice Oohs／Choir Aahs。"""
import os
import shutil
import subprocess
import wave
from pathlib import Path

SOUNDFONT = Path(os.environ.get("SOUNDFONT", "/usr/share/sounds/sf2/FluidR3_GM.sf2"))


def render(job, wav):
    if shutil.which("timidity") is None:
        raise RuntimeError("找不到 timidity（sudo apt install timidity）")
    if not SOUNDFONT.exists():
        raise RuntimeError(f"找不到 SoundFont：{SOUNDFONT}（可用環境變數 SOUNDFONT 指定）")
    r = subprocess.run(["timidity", "-x", f"soundfont {SOUNDFONT}", "-Ow", "-s", "44100", "-o", str(wav),
                        str(job.midi_expr)], capture_output=True, timeout=300)
    if r.returncode or not Path(wav).exists():
        raise RuntimeError("timidity 失敗：" + (r.stderr or r.stdout).decode(errors="replace")[-500:])
    starts = [n.start for p in job.score.parts for n in p.notes]
    _pad_start(wav, job.score.sec(min(starts)) if starts else 0)


def _pad_start(path, sec):
    """timidity 會剪掉第一個音之前的靜音；補回來，WAV 才和譜、f0 CSV 對齊。"""
    with wave.open(str(path)) as w:
        params, data = w.getparams(), w.readframes(w.getnframes())
    with wave.open(str(path), "wb") as w:
        w.setparams(params)
        w.writeframes(bytes(int(round(sec * params.framerate)) * params.nchannels * params.sampwidth) + data)
