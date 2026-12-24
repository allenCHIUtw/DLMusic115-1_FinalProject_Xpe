"""階段 0：讀寫譜。.mid 直接讀；.musicxml／.mxl／.mscz 先經 MuseScore 轉成 MIDI。

移調樂器（例如 B♭ 小號）在 MIDI 裡已經是實音，所以後面的階段都不用再處理移調。
"""
import tempfile
from pathlib import Path

import mido

from .musescore import convert
from .types import Note, Part, Score

BEND_RANGE = 2      # 半音


def read_score(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() in (".mid", ".midi"):
        return _read_midi(path)
    with tempfile.TemporaryDirectory() as d:
        return _read_midi(convert(path, Path(d) / "score.mid"))


def _read_midi(path):
    mid = mido.MidiFile(path)
    tpb = mid.ticks_per_beat
    parts, tempos, meters = {}, {0.0: 120.0}, {0.0: (4, 4)}
    for i, track in enumerate(mid.tracks):
        tick, active, program = 0, {}, {}
        for msg in track:
            tick += msg.time
            beat = tick / tpb
            if msg.type == "set_tempo":
                tempos[beat] = mido.tempo2bpm(msg.tempo)
            elif msg.type == "time_signature":
                meters[beat] = (msg.numerator, msg.denominator)
            elif msg.type == "program_change":
                program[msg.channel] = msg.program
            elif msg.type == "note_on" and msg.velocity > 0:
                active.setdefault((msg.channel, msg.note), []).append((beat, msg.velocity))
            elif msg.type in ("note_on", "note_off") and active.get((msg.channel, msg.note)):
                start, vel = active[msg.channel, msg.note].pop(0)
                if beat > start:
                    part = parts.setdefault((i, msg.channel), Part(
                        track.name or f"Track {i}", program.get(msg.channel, 0), [], msg.channel == 9))
                    part.notes.append(Note(start, beat, msg.note, vel))
    for p in parts.values():
        p.notes.sort(key=lambda n: (n.start, n.pitch))
    return Score(list(parts.values()), sorted(tempos.items()), [(b, *m) for b, m in sorted(meters.items())])


def write_midi(path, score, curves=None, tpb=480):
    """curves：{聲部 index: F0Curve}，給了就用 pitch bend 表現走音、滑音和抖音。"""
    mid = mido.MidiFile(ticks_per_beat=tpb)
    tick = lambda b: int(round(b * tpb))
    meta = [(tick(b), 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(v))) for b, v in score.tempos]
    meta += [(tick(b), 0, mido.MetaMessage("time_signature", numerator=n, denominator=d)) for b, n, d in score.meters]
    _add_track(mid, "", meta)
    channels = [c for c in range(16) if c != 9]
    for i, part in enumerate(score.parts):
        ch = 9 if part.is_drum else channels[i % 15]
        ev = [(0, 0, mido.Message("program_change", channel=ch, program=part.program)),
              (0, 0, mido.Message("control_change", channel=ch, control=7, value=part.volume))]
        curve = (curves or {}).get(i)
        if curve is not None:
            for cc, v in ((101, 0), (100, 0), (6, BEND_RANGE), (38, 0)):
                ev.append((0, 0, mido.Message("control_change", channel=ch, control=cc, value=v)))
            ev += _bends(part.notes, curve, score, ch, tick)
        for n in part.notes:
            ev.append((tick(n.end), 1, mido.Message("note_off", channel=ch, note=n.pitch)))
            ev.append((tick(n.start), 3, mido.Message("note_on", channel=ch, note=n.pitch, velocity=n.vel)))
        _add_track(mid, part.name, ev)
    mid.save(path)
    return Path(path)


def _bends(notes, curve, score, ch, tick):
    ev, last = [], None
    for n in notes:
        a, b = (int(round(score.sec(t) / curve.hop)) for t in (n.start, n.end))
        for k in range(a, min(b, len(curve.midi))):
            dev = curve.midi[k] - n.pitch
            if dev != dev:      # nan：無聲
                continue
            v = max(-8192, min(8191, int(round(dev / BEND_RANGE * 8192))))
            if v != last:
                at = max(tick(n.start), tick(score.beat(k * curve.hop)))
                ev.append((at, 2, mido.Message("pitchwheel", channel=ch, pitch=v)))
                last = v
    return ev


def _add_track(mid, name, events):
    """events：[(tick, 同 tick 時的順序, message)]"""
    track = mid.add_track(name)
    now = 0
    for t, _, msg in sorted(events, key=lambda e: e[:2]):
        track.append(msg.copy(time=t - now))
        now = t
