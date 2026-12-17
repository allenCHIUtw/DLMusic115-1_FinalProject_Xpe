"""階段 1：從樂器譜選出要唱的聲部。

    skyline  取最高音，得到一條單音旋律（鋼琴主旋律、小提琴雙音留上方音）
    satb     把和弦拆成四部，依「當下還在響的音」由高到低分配
輸出的每個聲部保證單音：同聲部前後重疊時，前一個音會被截短。
"""
from .types import Part

VOICES = ("soprano", "alto", "tenor", "bass")


def find_part(score, programs=None, name=None):
    """優先用聲部名稱（部分符合），再用樂器編號；有多個時取音最多的。"""
    parts = [p for p in score.parts if not p.is_drum and p.notes]
    if name:
        hit = [p for p in parts if name.lower() in p.name.lower()]
    elif programs:
        hit = [p for p in parts if programs[0] <= p.program <= programs[1]]
    else:
        hit = parts
    if not hit:
        have = "、".join(f"{p.name}(program {p.program})" for p in parts) or "無"
        raise ValueError(f"找不到符合的聲部（name={name}, programs={programs}）；譜中有：{have}")
    return max(hit, key=lambda p: len(p.notes))


def make_mono(notes):
    """截短重疊；同時起音的取最高音。"""
    out = []
    for n in sorted(notes, key=lambda n: (n.start, -n.pitch)):
        if out and n.start == out[-1].start:
            continue
        if out and out[-1].end > n.start:
            out[-1] = out[-1].moved(end=n.start)
        out.append(n)
    return out


def skyline(part):
    """捨棄「有更高的音蓋住它至少一半時間」的音。

    只看起音瞬間會誤刪連奏：前一個較高音的尾巴常和下一個音重疊一點點（POP909 重疊中位數約 5%）。
    """
    covered = lambda n, m: (m.pitch > n.pitch and m.start <= n.start
                            and min(m.end, n.end) - n.start >= 0.5 * (n.end - n.start))
    keep = [n for n in part.notes if not any(covered(n, m) for m in part.notes)]
    return {"melody": make_mono(keep)}


def satb(part):
    """每個起音時刻，把正在響的音由高到低排名後分給四部。

    1 音 → S；2 音 → S B；3 音 → S A B；4 音以上 → S A（最高兩音）、T B（最低兩音），中間的音捨棄。
    """
    voices = {v: [] for v in VOICES}
    for t in sorted({n.start for n in part.notes}):
        sounding = sorted((n for n in part.notes if n.start <= t < n.end), key=lambda n: -n.pitch)
        k = len(sounding)
        order = {1: ("soprano",), 2: ("soprano", "bass"), 3: ("soprano", "alto", "bass")}.get(k, VOICES)
        picked = sounding if k <= 4 else sounding[:2] + sounding[-2:]
        for v, n in zip(order, picked):
            if n.start == t:
                voices[v].append(n)
    return {v: make_mono(ns) for v, ns in voices.items() if ns}


METHODS = {"skyline": skyline, "satb": satb}


def select(part, method):
    return METHODS[method](part)
