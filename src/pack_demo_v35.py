"""把 runs/demo_v3AH/showcase.html（v3_AH 與 v3 並排比較）和它用到的音檔包成單一 HTML，可直接傳給別人。

頁面裡所有音檔路徑都經過 SRC(路徑)；這裡把每個用到的 WAV 轉成 MP3 內嵌，再把 SRC 改成查表。
v3 的補回結果從 ../demo_v3/ 讀，所以要先有 runs/demo_v3（python src/demo_v3.py ... 同一個 --seed）。

    python src/pack_demo_v35.py            # → runs/demo_v3AH/Hum-to-Inpaint_v3AH_demo.html
"""
import base64
import io
import json
import re
from pathlib import Path

import soundfile as sf

DEMO = Path(__file__).resolve().parents[1] / "runs" / "demo_v3AH"
COMMON = ["original", "cut", "hum_clean", "hum_typical", "hum_heavy", "hum_real_audio"]
FILLS = ["fill_clean", "fill_typical", "fill_heavy", "fill_real", "fill_nohum"]

page = (DEMO / "showcase.html").read_text(encoding="utf-8")
songs = json.loads(re.search(r"const SONGS=(\[.*?\]);", page).group(1))
dirs = re.findall(r'dir:"([^"]*)"', page)

paths = [f"{s['id']}_{k}.wav" for s in songs for k in COMMON]
paths += [f"{d}{s['id']}_{k}.wav" for d in dirs for s in songs for k in FILLS]
audio = {}
for rel in paths:
    y, sr = sf.read(DEMO / rel, dtype="float32")
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="MP3")
    audio[rel] = "data:audio/mpeg;base64," + base64.b64encode(buf.getvalue()).decode()

old = "const SRC=p=>p;"
assert page.count(old) == 1
page = page.replace(old, f"const AUDIO={json.dumps(audio)};\nconst SRC=p=>AUDIO[p];")
out = DEMO / "Hum-to-Inpaint_v3AH_demo.html"
out.write_text(page, encoding="utf-8")
print(f"{out}  {out.stat().st_size / 1e6:.1f} MB，{len(audio)} 段音檔")
