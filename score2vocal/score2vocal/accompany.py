"""伴奏：沒被選去唱的聲部，跟著人聲換調。"""
from .types import Part

VOLUME = 115    # 伴奏的 CC7；在 5 首 POP909 上量過音量比例後選定（人聲見 types.Part.volume）


def accompaniment(score, picked, lines, key):
    """回傳移調後的伴奏聲部。

    有其他聲部時就用它們（例如 POP909 的 BRIDGE、PIANO）；只有一個聲部時，用它沒被唱到的音（鋼琴左手）。
    key 只含換調、不含人聲的八度移動，伴奏才會留在原本的音域。鼓不移調。
    """
    others = [p for p in score.parts if p is not picked and p.notes]
    if not others:
        sung = {(n.start, n.pitch) for notes in lines.values() for n in notes}
        others = [Part(picked.name, picked.program, [n for n in picked.notes if (n.start, n.pitch) not in sung])]
    return [Part(p.name, p.program, p.notes if p.is_drum else [_shift(n, key) for n in p.notes], p.is_drum, VOLUME)
            for p in others if p.notes]


def _shift(n, key):
    p = n.pitch + key
    return n.moved(pitch=p + 12 if p < 0 else p - 12 if p > 127 else p)
