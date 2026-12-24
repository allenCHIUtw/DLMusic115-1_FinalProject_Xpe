"""階段 2：把樂器旋律改成人唱得出來的譜。這是本專案可以做研究貢獻的地方，目前是規則式 baseline。

    1. 音域：整個聲部一起移動，讓超出音域的時間最短（不逐音移動，旋律線才不會斷）
       只移八度（調不變），或先換調再移八度（choose_shifts 的 allow_key）
    2. 快速音：短於 min_note_sec 的音併入前一個音
    3. 換氣：一口氣超過 max_phrase_sec 時，在樂句後半空得出最多時間的音尾換氣
仍超出音域的音不會偷偷修掉，會列在 report 讓人決定。
"""
from dataclasses import dataclass


@dataclass
class SingableConfig:
    low: int
    high: int
    min_note_sec: float = 0.10
    max_phrase_sec: float = 8.0
    breath_sec: float = 0.25


def _cost(hist, shift, low, high):
    """(超出音域的拍數 × 半音數, 平均音高離音域中心幾個半音)；hist = {音高: 總拍數}。"""
    out = sum(d * max(low - p - shift, p + shift - high, 0) for p, d in hist.items())
    mean = sum(d * (p + shift) for p, d in hist.items()) / sum(hist.values())
    return round(out, 6), abs(mean - (low + high) / 2)


def choose_shifts(lines, ranges, allow_key=False):
    """lines {聲部: notes}、ranges {聲部: (low, high)} → (key, {聲部: 總共移幾個半音})。

    key ∈ [−6, 5] 是換調的半音數，所有聲部共用，伴奏也只移這個量；八度由各聲部自己選。
    超出音域的量相同時，選換調最少的，所以本來就唱得到的歌不會被換調。
    """
    hists = {}
    for v, notes in lines.items():
        h = hists[v] = {}
        for n in notes:
            h[n.pitch] = h.get(n.pitch, 0) + n.end - n.start
    best = None
    for key in (range(-6, 6) if allow_key else (0,)):
        shifts, out, off = {}, 0, 0
        for v, h in hists.items():
            if not h:
                shifts[v] = key
                continue
            (o, d), _, s = min((_cost(h, key + 12 * k, *ranges[v]), abs(key + 12 * k), key + 12 * k)
                               for k in range(-5, 6))
            shifts[v], out, off = s, out + o, off + d
        cand = (round(out, 6), abs(key), off), key, shifts
        if best is None or cand[0] < best[0]:
            best = cand
    return best[1], best[2]


def merge_short(notes, score, min_sec):
    out, merged = [], 0
    for n in notes:
        short = score.sec(n.end) - score.sec(n.start) < min_sec - 1e-9
        if short and out and score.sec(n.start) - score.sec(out[-1].end) < 0.05:
            out[-1] = out[-1].moved(end=n.end)
            merged += 1
        else:
            out.append(n)
    return out, merged


def add_breaths(notes, score, max_phrase, breath):
    out, added = list(notes), 0
    start = 0               # 這一口氣的第一個音
    i = 0
    while i < len(out):
        if i > start and score.sec(out[i].start) - score.sec(out[i - 1].end) >= breath - 1e-6:
            start = i
        if i > start and score.sec(out[i].end) - score.sec(out[start].start) > max_phrase:
            def room(k):        # 音 k 最多縮短一半時，後面能空出幾秒（夠換氣就不再比大小）
                mid = (score.sec(out[k].start) + score.sec(out[k].end)) / 2
                return min(score.sec(out[k + 1].start) - mid, breath), out[k].end - out[k].start
            j = max(range(start + (i - start) // 2, i), key=room)
            if room(j)[0] < breath - 1e-6:      # 後半都是短音：往前半找
                j = max(range(start, i), key=room)
            end = score.sec(out[j + 1].start) - room(j)[0]
            out[j] = out[j].moved(end=min(out[j].end, score.beat(end)))
            added += 1
            start = j + 1
            i = j + 1
            continue
        i += 1
    return out, added


def make_singable(notes, score, cfg, shift=None):
    """回傳 (改好的 notes, report)。shift：移幾個半音，None 時自動選八度（不換調）。"""
    if not notes:
        return [], {"notes_in": 0, "notes_out": 0}
    if shift is None:
        shift = choose_shifts({"v": notes}, {"v": (cfg.low, cfg.high)})[1]["v"]
    out = [n.moved(pitch=n.pitch + shift) for n in notes]
    out, merged = merge_short(out, score, cfg.min_note_sec)
    out, breaths = add_breaths(out, score, cfg.max_phrase_sec, cfg.breath_sec)
    bad = [n for n in out if not cfg.low <= n.pitch <= cfg.high]
    return out, {"notes_in": len(notes), "notes_out": len(out), "shift_semitones": shift,
                 "merged_short": merged, "breaths_added": breaths,
                 "out_of_range": [{"beat": round(n.start, 3), "pitch": n.pitch} for n in bad]}
