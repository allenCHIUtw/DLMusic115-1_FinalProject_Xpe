"""產生三個自編的短測試譜（piano／violin／trumpet），不含任何既有歌曲。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from score2vocal.io_score import write_midi  # noqa: E402
from score2vocal.types import Note, Part, Score  # noqa: E402


def line(pitches, dur, start=0.0):
    return [Note(start + i * dur, start + (i + 1) * dur, p) for i, p in enumerate(pitches)]


def main(out=ROOT / "examples"):
    tune = [72, 74, 76, 79, 77, 76, 74, 72, 74, 76, 77, 81, 79, 77, 76, 74]
    chords = [(48, 55, 64), (53, 57, 65), (55, 59, 65), (48, 55, 64)]
    left = [Note(4 * i, 4 * i + 4, p, 60) for i, c in enumerate(chords) for p in c]
    piano = Part("Piano", 0, sorted(line(tune, 1.0) + left, key=lambda n: (n.start, n.pitch)))
    # 小提琴：高音域，中間有一串 32 分音符快速音
    violin = Part("Violin", 40, line([88, 91, 93, 96], 1.0) + line([93, 95, 96, 98, 100, 98, 96, 95], 0.125, 4.0)
                  + line([93, 91, 88], 1.0, 5.0))
    trumpet = Part("Trumpet", 56, line([67, 72, 76, 79, 76, 72, 67, 72], 1.0))
    return [write_midi(Path(out) / f"{p.name.lower()}.mid", Score([p], [(0.0, 90.0)])) for p in (piano, violin, trumpet)]


if __name__ == "__main__":
    print(*main(), sep="\n")
