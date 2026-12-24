import shutil
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.make_examples import main as make_examples  # noqa: E402
from score2vocal.expression import ExpressionConfig, make_curve  # noqa: E402
from score2vocal.io_score import read_score, write_midi  # noqa: E402
from score2vocal.pipeline import load_config, run  # noqa: E402
from score2vocal.select_part import satb, skyline  # noqa: E402
from score2vocal.singable import SingableConfig, choose_shifts, make_singable  # noqa: E402
from score2vocal.types import Note, Part, Score  # noqa: E402


def mono(notes):
    return all(a.end <= b.start + 1e-9 for a, b in zip(notes, notes[1:]))


def test_tempo_map_roundtrip():
    s = Score([], [(0.0, 120.0), (4.0, 60.0)])
    assert s.sec(4) == pytest.approx(2) and s.sec(6) == pytest.approx(4)
    for b in (0, 1.5, 4, 7.25):
        assert s.beat(s.sec(b)) == pytest.approx(b)


def test_midi_roundtrip(tmp_path):
    s = Score([Part("A", 56, [Note(0, 1, 60), Note(1, 2, 60), Note(2.5, 3, 67)])], [(0.0, 90.0), (2.0, 70.0)])
    r = read_score(write_midi(tmp_path / "a.mid", s))
    assert [(n.start, n.end, n.pitch) for n in r.parts[0].notes] == [(0, 1, 60), (1, 2, 60), (2.5, 3, 67)]
    assert r.parts[0].program == 56 and r.tempos[1][1] == pytest.approx(70, abs=0.01)


def test_skyline_keeps_melody_over_chords():
    p = Part("p", 0, [Note(0, 4, 48), Note(0, 1, 72), Note(1, 2, 74), Note(2, 4, 76), Note(2, 4, 55)])
    assert [n.pitch for n in skyline(p)["melody"]] == [72, 74, 76]


def test_skyline_keeps_legato_overlap():
    p = Part("p", 0, [Note(0, 1.05, 72), Note(1, 2, 70), Note(2, 3, 67)])
    ns = skyline(p)["melody"]
    assert [n.pitch for n in ns] == [72, 70, 67] and mono(ns)


def test_breath_goes_where_there_is_room():
    s = Score([], [(0.0, 60.0)])
    durs = [0.2] * 10 + [1.0] + [0.2] * 40
    starts = np.concatenate([[0], np.cumsum(durs)])
    out, rep = make_singable([Note(a, b, 70) for a, b in zip(starts, starts[1:])], s, SingableConfig(60, 81))
    assert out[11].start - out[10].end == pytest.approx(0.25)


def test_satb_is_mono_and_ordered():
    p = Part("p", 0, [Note(0, 4, x) for x in (48, 55, 64, 72)] + [Note(4, 8, x) for x in (47, 55, 62, 67, 74)])
    v = satb(p)
    assert {k: [n.pitch for n in ns] for k, ns in v.items()} == {
        "soprano": [72, 74], "alto": [64, 67], "tenor": [55, 55], "bass": [48, 47]}
    assert all(mono(ns) for ns in v.values())


def test_octave_shift_preserves_intervals():
    notes = [Note(i, i + 1, p) for i, p in enumerate((88, 91, 95))]
    out, rep = make_singable(notes, Score([]), SingableConfig(60, 81))
    assert np.diff([n.pitch for n in out]).tolist() == [3, 4]
    assert all(60 <= n.pitch <= 81 for n in out) and rep["out_of_range"] == []


def test_out_of_range_is_reported():
    _, rep = make_singable([Note(0, 1, 40), Note(1, 2, 90)], Score([]), SingableConfig(60, 81))
    assert rep["out_of_range"]


def test_breaths_limit_phrase_length():
    s = Score([], [(0.0, 60.0)])
    out, rep = make_singable([Note(i, i + 1, 70) for i in range(30)], s, SingableConfig(60, 81))
    assert rep["breaths_added"] >= 3 and mono(out)
    start = out[0].start
    for a, b in zip(out, out[1:]):
        assert a.end - start <= 8 + 1e-6
        if b.start - a.end >= 0.25 - 1e-6:
            start = b.start


def test_curve_in_tune_and_seeded():
    s = Score([], [(0.0, 60.0)])
    n = [Note(0, 1, 60), Note(2, 3, 64)]
    c = make_curve(n, s, ExpressionConfig(vibrato_depth=0))
    assert np.allclose(c.midi[:100], 60) and np.isnan(c.midi[150]) and np.allclose(c.midi[200:300], 64)
    a, b = (make_curve(n, s, ExpressionConfig(sigma=1, seed=3)).midi for _ in range(2))
    assert np.array_equal(a, b, equal_nan=True) and not np.allclose(a[:100], 60, atol=1e-3)


@pytest.mark.parametrize("source", ["piano", "violin", "trumpet"])
def test_end_to_end_without_audio(tmp_path, source):
    make_examples(tmp_path)
    rep = run(tmp_path / f"{source}.mid", tmp_path / "out", source, "soprano", renderer=None, sigma=1.0)
    voice = load_config("voices")["soprano"]
    notes = read_score(tmp_path / "out/vocal.mid").parts[0].notes
    assert notes and mono(notes)
    assert all(voice["low"] <= n.pitch <= voice["high"] for n in notes) or rep["voices"]["soprano"]["out_of_range"]
    assert (tmp_path / "out/f0_soprano.csv").exists()


@pytest.mark.skipif(shutil.which("timidity") is None, reason="需要 timidity")
def test_wav_keeps_leading_silence(tmp_path):
    write_midi(tmp_path / "a.mid", Score([Part("A", 0, [Note(6, 8, 69)])], [(0.0, 120.0)]))    # 3 秒後才開始
    run(tmp_path / "a.mid", tmp_path / "out")
    with wave.open(str(tmp_path / "out/vocal.wav")) as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.abs(np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, ch).astype(int)).max(1)
    assert np.argmax(x > 0.1 * x.max()) / sr == pytest.approx(3.0, abs=0.15)


def line(*pitches):
    return [Note(i, i + 1, p) for i, p in enumerate(pitches)]


def test_key_change_only_when_needed():
    r = {"v": (60, 81)}
    assert choose_shifts({"v": line(62, 70, 80)}, r, True) == (0, {"v": 0})
    assert choose_shifts({"v": line(55, 65, 75)}, r, False)[0] == 0
    key, s = choose_shifts({"v": line(55, 65, 75)}, r, True)      # 低 5 個半音，升 5 剛好
    assert (key, s["v"]) == (5, 5)


def test_satb_voices_share_key():
    lines = {"soprano": line(57, 75), "bass": line(37, 55)}
    key, s = choose_shifts(lines, {"soprano": (60, 81), "bass": (40, 62)}, True)
    assert key == 3 and all((x - key) % 12 == 0 for x in s.values())


def test_accompaniment_follows_key_not_octave(tmp_path):
    drum = Part("Drums", 0, [Note(0, 1, 36)], True)
    src = Score([Part("MELODY", 0, line(79, 89, 98)), Part("PIANO", 0, line(48, 52, 55)), drum])
    write_midi(tmp_path / "a.mid", src)
    rep = run(tmp_path / "a.mid", tmp_path / "o", part="MELODY", renderer=None, transpose="key", accompany=True)
    key, total = rep["key_shift"], rep["voices"]["soprano"]["shift_semitones"]
    assert key != 0 and total != key and (total - key) % 12 == 0
    mix = {p.name: [n.pitch for n in p.notes] for p in read_score(tmp_path / "o/mix.mid").parts}
    assert mix["soprano"] == [p + total for p in (79, 89, 98)]
    assert mix["PIANO"] == [p + key for p in (48, 52, 55)] and mix["Drums"] == [36]


def test_single_piano_uses_left_hand_as_accompaniment(tmp_path):
    write_midi(tmp_path / "a.mid", Score([Part("Piano", 0, [Note(0, 2, 48), Note(0, 1, 72), Note(1, 2, 74)])]))
    run(tmp_path / "a.mid", tmp_path / "o", renderer=None, accompany=True)
    parts = read_score(tmp_path / "o/mix.mid").parts
    assert [[n.pitch for n in p.notes] for p in parts] == [[72, 74], [48]]


def test_svs_segments_match_score_and_curve():
    from score2vocal.render.svs import FPS, PAD, segments
    s = Score([], [(0.0, 60.0)])
    notes = [Note(2, 3, 60), Note(3, 4, 64), Note(30, 31, 67)]
    curve = make_curve(notes, s, ExpressionConfig(vibrato_depth=0, glide_sec=0))
    segs = segments(notes, curve, s, "lu")
    assert [g["start"] for g in segs] == pytest.approx([2 - PAD, 30 - PAD])
    m = segs[0]["meta"]
    assert m["phoneme"].split() == ["<SP>", "zh_lu1", "zh_lu1", "<SP>"]
    assert sum(map(float, m["duration"].split())) == pytest.approx(2 + 2 * PAD)
    f0 = np.array(m["f0"].split(), float)
    assert len(f0) == round((2 + 2 * PAD) * FPS) and f0[0] == 0 and f0[-1] == 0
    mid = int((PAD + 0.5) * FPS)
    assert f0[mid] == pytest.approx(261.6, abs=0.2) and f0[mid + FPS] == pytest.approx(329.6, abs=0.2)
