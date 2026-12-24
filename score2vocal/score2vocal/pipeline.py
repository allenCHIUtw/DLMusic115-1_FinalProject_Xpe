"""整條流程：讀譜 → 選聲部 → 可唱化 → 表情 → 發聲。"""
import json
from pathlib import Path

from .accompany import accompaniment
from .expression import ExpressionConfig, make_curve, save_csv
from .io_score import read_score, write_midi
from .render import RENDERERS
from .render.base import RenderJob
from .select_part import find_part, select
from .singable import SingableConfig, choose_shifts, make_singable
from .types import Part, Score

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def load_config(name):
    data = json.loads((CONFIGS / f"{name}.json").read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def run(src, out_dir, source="piano", voice="soprano", part=None, method=None,
        sigma=0.0, seed=0, renderer="timidity",
        transpose="octave", accompany=False, options=None, *, curve_fn=make_curve):
    """transpose：octave 只移八度；key 允許換調。accompany：另外輸出人聲＋伴奏（mix.*）。
    voice：skyline 時的目標人聲；satb 時忽略（四部各用自己的音域）。renderer=None 時不發聲。"""
    sources, voices = load_config("sources"), load_config("voices")
    src_cfg = sources[source]
    score = read_score(src)
    picked = find_part(score, src_cfg["programs"], part)
    lines = select(picked, method or src_cfg["select"])

    lines = {voice if name == "melody" else name: notes for name, notes in lines.items()}
    key, shifts = choose_shifts(lines, {v: (voices[v]["low"], voices[v]["high"]) for v in lines}, transpose == "key")
    parts, curves = [], {}
    report = {"input": str(src), "part": picked.name, "source": source, "key_shift": key, "voices": {}}
    for v, notes in lines.items():
        cfg = SingableConfig(voices[v]["low"], voices[v]["high"], src_cfg["min_note_sec"])
        sung, rep = make_singable(notes, score, cfg, shifts[v])
        curves[len(parts)] = curve_fn(sung, score, ExpressionConfig(sigma=sigma, seed=seed + len(parts)))
        parts.append(Part(v, voices[v]["program"], sung))
        report["voices"][v] = rep

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vocal = Score(parts, score.tempos, score.meters)
    jobs = {"vocal": vocal}
    if accompany:
        acc = accompaniment(score, picked, lines, key)
        report["accompaniment"] = [p.name for p in acc]
        jobs["mix"] = Score(parts + acc, score.tempos, score.meters)     # 人聲在前，curves 的 index 才對得上
    for i, p in enumerate(parts):
        save_csv(out / f"f0_{p.name}.csv", curves[i])
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for stem, sc in jobs.items():
        job = RenderJob(sc, curves, write_midi(out / f"{stem}.mid", sc),
                        write_midi(out / f"{stem}_expr.mid", sc, curves), options or {})
        if renderer:
            RENDERERS[renderer](job, out / f"{stem}.wav")
    return report
