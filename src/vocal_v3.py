"""v3 接 score2vocal：把生成結果的 MELODY 改成人聲演唱，把哼唱特徵變成聽得到的哼唱。

    parts_of(seq) ─→ sing()  MELODY 可唱化（只移八度、併快速音、換氣）→ 滑音／抖音 → 人聲；BASS、HARM 當伴奏
    h̃ 特徵 (L, 3) ─→ hum()   每格音高直接變成 F0 曲線，走音和漂移都聽得到（generate_v3.hum_notes 會四捨五入到半音）

只影響試聽用的輸出，不改模型、訓練和評估。只移八度、不換調，因為補全段要和前後文同調。
demo_v3.py、generate_v3.py 加 --vocal soprano 就會用到；程式在 score2vocal/，說明見 score2vocal/README.md。
"""
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
# score2vocal/ 可以放在專案裡，也可以和專案並排
S2V = next((d for d in (ROOT / "score2vocal", ROOT.parent / "score2vocal") if (d / "score2vocal").is_dir()), ROOT / "score2vocal")
sys.path[:0] = [p for p in (str(ROOT), str(S2V)) if p not in sys.path]
from dataloader.POPloader_v3 import STEPS_PER_BEAT  # noqa: E402
from score2vocal.accompany import VOLUME  # noqa: E402
from score2vocal.expression import ExpressionConfig, make_curve  # noqa: E402
from score2vocal.io_score import write_midi  # noqa: E402
from score2vocal.pipeline import load_config  # noqa: E402
from score2vocal.render import RENDERERS  # noqa: E402
from score2vocal.render.base import RenderJob  # noqa: E402
from score2vocal.singable import SingableConfig, make_singable  # noqa: E402
from score2vocal.types import F0Curve, Note, Part, Score  # noqa: E402

VOICES = load_config("voices")
SINGER = {"soprano": "female", "alto": "female", "tenor": "male", "bass": "male"}     # svs 的參考歌聲
HUM_RANGE = (48, 81)        # 哼唱本身不限聲部，只避開 SoundFont 唱不好的極端音域


def add_args(parser):
    parser.add_argument("--vocal", choices=list(VOICES), help="另外輸出人聲版：旋律用這個聲部唱，並把哼唱變成人聲")
    parser.add_argument("--vocal-renderer", choices=["timidity", "svs"], default="timidity",
                        help="timidity：SoundFont 人聲；svs：SoulX-Singer，較像真人（需先安裝，見 score2vocal/README.md）")


def _note(start, length, pitch, vel):
    return Note(start / STEPS_PER_BEAT, (start + length) / STEPS_PER_BEAT, int(pitch), max(1, min(127, int(vel))))


def _emit(stem, score, curves, renderer, voice):
    """寫 <stem>.mid、<stem>.wav；MIDI 含 pitch bend。"""
    mid = write_midi(Path(f"{stem}.mid"), score, curves)
    wav = Path(f"{stem}.wav")
    RENDERERS[renderer](RenderJob(score, curves, mid, mid, {"singer": SINGER[voice]}), wav)
    sr, y = wavfile.read(wav)           # 峰值調成 0.9，和 generate_v3.write_wav 一致，並排比較才不會差在音量
    y = y.astype(np.float64)
    wavfile.write(wav, sr, (y * 0.9 * 32767 / max(np.abs(y).max(), 1e-9)).astype(np.int16))


def sing(parts, bpm, stem, voice="soprano", renderer="timidity", shift=None):
    """parts_of() 的輸出 → 人聲＋伴奏。回傳可唱化 report；沒有旋律音時回傳 None、不寫檔。

    shift：旋律移幾個半音（12 的倍數），None 時自動選。同一片段的各版本要用同一個值，才不會差八度。
    """
    tracks = {name: [_note(s, n, p, v * scale) for s, n, p, v in notes] for name, notes, scale in parts}
    score = Score([], [(0.0, float(bpm))])
    cfg = VOICES[voice]
    notes, report = make_singable(tracks.pop("MELODY"), score, SingableConfig(cfg["low"], cfg["high"]), shift)
    if not notes:
        return None
    score.parts = [Part(voice, cfg["program"], notes)]
    score.parts += [Part(name, 0, ns, volume=VOLUME) for name, ns in tracks.items() if ns]
    _emit(stem, score, {0: make_curve(notes, score, ExpressionConfig())}, renderer, voice)
    return report


def hum(feat, ref_pitch, bpm, stem, offset=0, voice="soprano", renderer="timidity", hop=0.01, glide=0.04):
    """哼唱特徵 (L, 3)（音高 − 中位數、有聲、起音）→ 哼唱聲。offset：這段哼唱從第幾格開始。

    ref_pitch 是中位數要放回的音高；整段再移八度到 HUM_RANGE。回傳是否有寫檔（整段無聲時 False）。
    """
    feat = np.asarray(feat, float)
    voiced = feat[:, 1] > 0
    if not voiced.any():
        return False
    pitch = np.where(voiced, feat[:, 0] + ref_pitch, np.nan)
    lo, hi = HUM_RANGE
    cost = lambda k: np.nansum(np.maximum(lo - pitch - 12 * k, 0) + np.maximum(pitch + 12 * k - hi, 0))
    pitch = pitch + 12 * min(range(-4, 5), key=lambda k: (cost(k), abs(k)))

    # 音符只負責起音；真正的音高在曲線裡。離音符超過 1.5 半音就換新音，pitch bend（±2 半音）才表現得出來
    notes, cur = [], None
    for t in range(len(feat) + 1):
        on = t < len(feat) and voiced[t]
        if cur and (not on or feat[t, 2] > 0 or abs(pitch[t] - cur[1]) > 1.5):
            notes.append(_note(offset + cur[0], t - cur[0], cur[1], 90))
            cur = None
        if on and cur is None:
            cur = (t, int(round(pitch[t])))
    score = Score([Part("HUM", VOICES[voice]["program"], notes)], [(0.0, float(bpm))])

    step = 60 / bpm / STEPS_PER_BEAT
    n = int(np.ceil((offset + len(feat)) * step / hop)) + 1
    idx = np.floor(np.arange(n) * hop / step + 1e-6).astype(int) - offset
    ok = (idx >= 0) & (idx < len(feat))
    midi = np.full(n, np.nan)
    midi[ok] = pitch[idx[ok]]
    for t in range(1, len(feat)):       # 沒有重新起音的相鄰格之間平滑過去，不要一格一格跳
        if voiced[t] and voiced[t - 1] and not feat[t, 2] > 0 and abs(pitch[t] - pitch[t - 1]) <= 1.5:
            a = int(round((offset + t) * step / hop))
            w = int(glide / hop)
            midi[a:a + w] = np.linspace(pitch[t - 1], pitch[t], w + 1)[1:][:len(midi[a:a + w])]
    _emit(stem, score, {0: F0Curve(hop, midi)}, renderer, voice)
    return True
