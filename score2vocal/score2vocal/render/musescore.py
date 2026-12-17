"""MuseScore 4 發聲：和在軟體裡換樂器播放相同，音準完全照譜，不含走音和抖音曲線。"""
from ..musescore import convert


def render(job, wav):
    convert(job.midi, wav)
