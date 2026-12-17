"""DDSP 歌聲模型：由 f0 與音量曲線合成人聲。尚未實作。

輸入：job.curves（f0）＋ 由 velocity 產生的音量曲線。要做的事：
    1. 用 VocalSet 等歌聲資料訓練 f0＋loudness → 音訊 的 decoder
    2. 補上音量曲線（F0Curve 目前只有音高）
"""


def render(job, wav):
    raise NotImplementedError("ddsp renderer 尚未實作，見 score2vocal/render/ddsp.py")
