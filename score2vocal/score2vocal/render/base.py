from dataclasses import dataclass, field
from pathlib import Path

from ..types import Score


@dataclass
class RenderJob:
    score: Score            # 改好的人聲譜
    curves: dict            # {聲部 index: F0Curve}
    midi: Path              # 沒有 pitch bend，給記譜軟體
    midi_expr: Path         # 有 pitch bend，給合成器
    options: dict = field(default_factory=dict)     # renderer 專用，例如 svs 的 singer、syllable
