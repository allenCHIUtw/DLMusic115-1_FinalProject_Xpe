"""各階段共用的資料結構。時間一律用「拍」（四分音符 = 1），要秒數時用 Score.sec()。"""
from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class Note:
    start: float
    end: float
    pitch: int          # 實音（concert pitch）
    vel: int = 80

    def moved(self, **kw):
        return replace(self, **kw)


@dataclass
class Part:
    name: str
    program: int = 0
    notes: list = field(default_factory=list)
    is_drum: bool = False
    volume: int = 110       # MIDI CC7；比伴奏略低，因為合成人聲本身較響


@dataclass
class Score:
    parts: list
    tempos: list = field(default_factory=lambda: [(0.0, 120.0)])    # [(拍, bpm)]，第一個在 0
    meters: list = field(default_factory=lambda: [(0.0, 4, 4)])     # [(拍, 分子, 分母)]

    def sec(self, beat):
        """拍 → 秒，考慮變速。"""
        total = 0.0
        for i, (b, bpm) in enumerate(self.tempos):
            nxt = self.tempos[i + 1][0] if i + 1 < len(self.tempos) else float("inf")
            if beat <= b:
                break
            total += (min(beat, nxt) - b) * 60 / bpm
        return total

    def beat(self, sec):
        """秒 → 拍，sec() 的反函數。"""
        for i, (b, bpm) in enumerate(self.tempos):
            last = i + 1 == len(self.tempos)
            if last or sec <= self.sec(self.tempos[i + 1][0]):
                return b + (sec - self.sec(b)) * bpm / 60


@dataclass
class F0Curve:
    """逐 frame 的演唱音高：DDSP／歌聲合成的輸入。midi 可帶小數，無聲為 nan。"""
    hop: float          # 秒
    midi: np.ndarray

    @property
    def hz(self):
        return 440.0 * 2 ** ((self.midi - 69) / 12)
