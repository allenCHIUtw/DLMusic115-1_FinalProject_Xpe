"""python -m score2vocal INPUT --source piano --voice soprano"""
import argparse
import json
from pathlib import Path

from .pipeline import load_config, run
from .render import RENDERERS
from .render.svs import SYLLABLES
from .select_part import METHODS


def main():
    p = argparse.ArgumentParser(prog="score2vocal", description="樂器譜 → 人聲／哼唱")
    p.add_argument("input", type=Path, help=".mid／.musicxml／.mxl／.mscz")
    p.add_argument("--source", choices=load_config("sources"), default="piano", help="來源樂器")
    p.add_argument("--voice", choices=load_config("voices"), default="soprano", help="目標人聲（satb 時忽略）")
    p.add_argument("--method", choices=METHODS, help="選聲部的方法（預設依來源樂器）")
    p.add_argument("--part", help="用聲部名稱指定，例如 MELODY（部分符合即可）")
    p.add_argument("--transpose", choices=["octave", "key"], default="octave",
                   help="octave：只移八度，調不變；key：允許換調，讓更多音落在音域內")
    p.add_argument("--accompany", action="store_true", help="另外輸出人聲＋伴奏（mix.*），伴奏跟著換調")
    p.add_argument("--sigma", type=float, default=0.0, help="走音強度，0 = 音準完美")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--renderer", choices=[*RENDERERS, "none"], default="timidity")
    p.add_argument("--syllable", choices=SYLLABLES, default="lu", help="svs：哼唱用的音節")
    p.add_argument("--singer", help="svs：assets/singers/ 裡的名稱（預設依聲部選 female／male）")
    p.add_argument("--out", type=Path, help="預設 outputs/<檔名>_<聲部>")
    a = p.parse_args()
    tag = "satb" if a.method == "satb" else a.voice
    out = a.out or Path(__file__).resolve().parents[1] / "outputs" / f"{a.input.stem}_{tag}"
    rep = run(a.input, out, a.source, a.voice, a.part, a.method, a.sigma, a.seed,
              None if a.renderer == "none" else a.renderer, a.transpose, a.accompany,
              {"syllable": a.syllable, "singer": a.singer})
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    print(f"輸出：{out}")


if __name__ == "__main__":
    main()
