"""POP909 試聽頁：同一段 30 秒，並排原曲、人聲＋伴奏、哼唱＋伴奏、只有人聲、只有伴奏。

    .venv/bin/python examples/make_listen_page.py --root <POP909 資料夾> 723 849 001 223 050
"""
import argparse
import html
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from score2vocal.accompany import accompaniment  # noqa: E402
from score2vocal.io_score import read_score, write_midi  # noqa: E402
from score2vocal.pipeline import run  # noqa: E402
from score2vocal.render import RENDERERS  # noqa: E402
from score2vocal.render.base import RenderJob  # noqa: E402
from score2vocal.select_part import find_part, skyline  # noqa: E402
from score2vocal.types import Score  # noqa: E402

TRACKS = (("orig", "原曲（鋼琴音色、原調）"), ("mix", "人聲＋伴奏"), ("hum", "走音哼唱＋伴奏（σ = 1.5）"),
          ("vocal", "只有人聲"), ("acc", "只有伴奏"))
CSS = """:root{color-scheme:light dark}body{font:16px/1.6 "Noto Sans TC","Noto Sans CJK TC",sans-serif;max-width:820px;
margin:0 auto;padding:24px 16px}h1{font-size:28px;margin:0 0 4px}h2{font-size:20px;margin:36px 0 4px}p{margin:0 0 8px}
.t{display:grid;grid-template-columns:220px minmax(0,1fr);align-items:center;gap:12px;padding:6px 0;border-top:1px solid #8884}
audio{width:100%}@media(max-width:600px){.t{grid-template-columns:minmax(0,1fr);gap:2px}}"""
JS = """const all=[...document.querySelectorAll('audio')];
for(const a of all)a.onplay=()=>{for(const b of all)if(b!==a&&!b.paused){
if(b.dataset.s===a.dataset.s)a.currentTime=b.currentTime;b.pause()}}"""


def render_score(score, wav, tmp):
    mid = write_midi(Path(tmp) / "x.mid", score)
    RENDERERS["timidity"](RenderJob(score, {}, mid, mid), wav)


def clip(src, dst, start, sec):
    """每個檔案調到相同響度，比較時才不會被音量影響。"""
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-t", str(sec), "-i", str(src),
                    "-af", "loudnorm=I=-18:TP=-1.5", "-ar", "44100", "-b:a", "192k", str(dst)], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("songs", nargs="+")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--voice", default="soprano")
    p.add_argument("--sec", type=float, default=30)
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "listen")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    body = []
    for s in a.songs:
        src = a.root / s / f"{s}.mid"
        score = read_score(src)
        mel = find_part(score, name="MELODY")
        start = max(0, score.sec(mel.notes[0].start) - 2)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            kw = dict(voice=a.voice, part="MELODY", transpose="key", accompany=True)
            rep = run(src, d / "clean", **kw)
            run(src, d / "hum", sigma=1.5, **kw)
            acc = accompaniment(score, mel, skyline(mel), rep["key_shift"])
            render_score(score, d / "orig.wav", d)
            render_score(Score(acc, score.tempos, score.meters), d / "acc.wav", d)
            wavs = {"orig": d / "orig.wav", "mix": d / "clean/mix.wav", "hum": d / "hum/mix.wav",
                    "vocal": d / "clean/vocal.wav", "acc": d / "acc.wav"}
            for k, w in wavs.items():
                clip(w, a.out / f"{s}_{k}.mp3", start, a.sec)
        key = rep["key_shift"]
        note = "沒有換調" if key == 0 else f"換調：{'升' if key > 0 else '降'} {abs(key)} 個半音（原曲仍是原調）"
        rows = "".join(f'<div class="t"><span>{html.escape(n)}</span><audio controls preload="metadata" data-s="{s}" '
                       f'src="{s}_{k}.mp3"></audio></div>' for k, n in TRACKS)
        body.append(f"<h2>POP909 {html.escape(s)}</h2><p>{note}</p>{rows}")
    page = a.out / "index.html"
    page.write_text(f'<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" '
                    f'content="width=device-width"><title>樂器轉人聲試聽</title><style>{CSS}</style><h1>樂器轉人聲試聽</h1>'
                    f'<p>播放中按另一個版本，會從同一個時間點接著播。音量已調成相近。</p>{"".join(body)}<script>{JS}</script></html>',
                    encoding="utf-8")
    print(page)


if __name__ == "__main__":
    main()
