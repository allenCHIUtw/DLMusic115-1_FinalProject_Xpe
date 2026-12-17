import json
import os
from pathlib import Path
import runpy

import numpy as np
import pytest

from examples.make_examples import main as make_examples
from score2vocal.expression import ExpressionConfig
from score2vocal.task2 import condition, export, vocal_frames
from score2vocal.train_pitch import fit
from score2vocal.types import Note, Score
from score2vocal.vocal_pitch import design, load_curve_model


def test_fit_and_reload(tmp_path):
    rng = np.random.default_rng(17)
    x = rng.normal(size=(1000, 12)).astype(np.float32)
    y = .1 * x[:, 0]
    y[:5] += 12
    weights = fit(x, y)
    assert weights[0] == pytest.approx(.1, abs=.01)
    path = tmp_path / "pitch.json"
    path.write_text(json.dumps(dict(version=1, weights=weights.tolist())))
    curve = load_curve_model(path)
    notes = [Note(0, 1, 60), Note(1, 2, 64), Note(3, 4, 67)]
    first = curve(notes, Score([]), ExpressionConfig()).midi
    transposed = curve([n.moved(pitch=n.pitch+12) for n in notes], Score([]), ExpressionConfig()).midi
    np.testing.assert_allclose(transposed, first+12)
    assert np.isnan(first[100:150]).all()
    with pytest.raises(ValueError):
        design([Note(0, 2, 60), Note(1, 2, 62)], Score([]))


def test_known_time_tempo_change_and_sustain():
    score = Score([], [(0., 120.), (2., 60.)])
    times = np.arange(900) / 100
    pitch = np.where(times < 1., 60., 64.)
    mask = np.zeros(256, bool)
    mask[64:96] = True
    hum, edges = condition(score, times, pitch, [0., 1., 2.], mask, start_beat=1.)
    assert edges[[0, 4, 8]].tolist() == [.5, 1., 2.]
    assert np.flatnonzero(hum[:, 2]).tolist() == [68, 72]
    assert hum[64].tolist() == [-4., 1., 0.]
    assert not hum[~mask].any()
    with pytest.raises(ValueError):
        condition(score, times, pitch, [], mask, start_beat=200.)
    mask[66], mask[180] = False, True
    with pytest.raises(ValueError):
        condition(score, times, pitch, [], mask)


@pytest.mark.parametrize("index,source,bars", [(0, "piano", 4), (1, "violin", 2), (2, "trumpet", 2)])
def test_instruments(tmp_path, index, source, bars):
    src = make_examples(tmp_path)[index]
    report = export(src, tmp_path, source, bars=bars, renderer=None)
    assert report["delay"] == 0
    with np.load(tmp_path / "input.npz") as data:
        mask, hum, edges = data["mask"], data["hum"], data["edges"]
    assert mask.dtype == np.bool_ and mask.sum() == bars * 16
    assert hum.shape == (256, 3) and hum.dtype == np.float32
    assert not hum[~mask].any() and np.isfinite(hum).all()
    assert edges[0] == 0 and hum[mask][0, 2] == 1
    assert np.median(hum[hum[:, 1] == 1, 0]) == 0


@pytest.mark.skipif("V35_GRID" not in os.environ, reason="需要提供參考格點程式的路徑")
def test_against_reference():
    # 僅測試讀取參考程式，不載入主模型。對比真正輸出的控制曲線。
    ref = runpy.run_path(os.environ["V35_GRID"])
    root = Path("outputs/task2")
    for name in ("piano", "piano_4", "violin", "trumpet", "piano_wav", "violin_wav", "trumpet_wav"):
        out = root / name
        _, times, pitch, starts = vocal_frames(out, "soprano")
        with np.load(out / "input.npz") as data:
            p, o = ref["quantize_f0"](np.nan_to_num(pitch), np.isfinite(pitch), times,
                                      data["edges"], onset_times=starts)
            expected = np.zeros_like(data["hum"])
            expected[data["mask"]] = ref["hum_features"](p, o)
            np.testing.assert_array_equal(data["hum"], expected, err_msg=name)
