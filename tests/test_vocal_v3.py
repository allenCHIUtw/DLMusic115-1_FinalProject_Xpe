"""src/vocal_v3.py 的檢查：python -m pytest tests/test_vocal_v3.py"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import vocal_v3  # noqa: E402
from score2vocal.io_score import read_score  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("timidity") is None, reason="需要 timidity")


def test_sing_keeps_key_and_timing(tmp_path):
    parts = [("MELODY", [(4, 4, 45, 90), (8, 8, 52, 90)], 1.0), ("BASS", [(0, 16, 33, 80)], 0.7), ("HARM", [], 0.45)]
    rep = vocal_v3.sing(parts, 90, tmp_path / "a", "soprano")
    got = {p.name: [(n.start, n.pitch) for n in p.notes] for p in read_score(tmp_path / "a.mid").parts}
    assert rep["shift_semitones"] % 12 == 0 and rep["shift_semitones"] > 0
    assert got == {"soprano": [(1, 45 + rep["shift_semitones"]), (2, 52 + rep["shift_semitones"])], "BASS": [(0, 33)]}
    assert (tmp_path / "a.wav").stat().st_size > 10000


def test_sing_without_melody_writes_nothing(tmp_path):
    assert vocal_v3.sing([("MELODY", [], 1.0), ("BASS", [(0, 4, 40, 80)], 0.7)], 90, tmp_path / "a") is None
    assert not list(tmp_path.iterdir())


def test_shared_shift_and_loudness(tmp_path):
    """指定 shift 時照用（各版本同八度），音量和 write_wav 一致。"""
    rep = vocal_v3.sing([("MELODY", [(0, 8, 79, 90)], 1.0)], 90, tmp_path / "a", "soprano", shift=-12)
    assert rep["shift_semitones"] == -12
    assert np.abs(wavfile.read(tmp_path / "a.wav")[1].astype(int)).max() / 32767 == pytest.approx(0.9, abs=0.01)


def f0_at(path, sec):
    sr, y = wavfile.read(path)
    y = y.astype(float).mean(1)[int(sec * sr):int((sec + 0.3) * sr)]
    import librosa
    return float(librosa.hz_to_midi(np.nanmedian(librosa.yin(y, fmin=100, fmax=900, sr=sr))))


def test_hum_is_audibly_out_of_tune(tmp_path):
    """走音要真的出現在聲音裡：兩個長音分別偏 +0.4、−0.3 半音。"""
    feat = np.zeros((16, 3)); feat[:, 1] = 1
    feat[:8, 0], feat[8:, 0] = 0.4, 4 - 0.3
    feat[[0, 8], 2] = 1
    assert vocal_v3.hum(feat, 62, 90, tmp_path / "h", offset=4)
    step = 60 / 90 / 4
    assert f0_at(tmp_path / "h.wav", (4 + 3) * step) == pytest.approx(62.4, abs=0.12)
    assert f0_at(tmp_path / "h.wav", (4 + 11) * step) == pytest.approx(65.7, abs=0.12)


def test_hum_singer_follows_voice(tmp_path, monkeypatch):
    seen = []
    def fake(job, wav):
        seen.append(job.options["singer"])
        wavfile.write(wav, 44100, np.ones(100, np.int16))
    monkeypatch.setitem(vocal_v3.RENDERERS, "svs", fake)
    feat = np.zeros((8, 3)); feat[:, 1] = 1
    for v in ("alto", "tenor"):
        vocal_v3.hum(feat, 60, 90, tmp_path / v, voice=v, renderer="svs")
    assert seen == ["female", "male"]


def test_silent_hum_writes_nothing(tmp_path):
    assert not vocal_v3.hum(np.zeros((8, 3)), 62, 90, tmp_path / "h")
