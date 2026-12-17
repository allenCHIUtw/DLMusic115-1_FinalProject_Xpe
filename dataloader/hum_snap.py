"""哼唱前處理：把哼唱特徵的音高校正整段音準偏差後吸附到半音。模型不變，在特徵送進模型前呼叫。

輸入、輸出都是 hum_features() 的格式 (..., T, 3) = [相對音高, 有聲, 起音]；只處理遮罩內的有聲格。
整段偏差只從哼唱本身估計（exp(2πi·音高) 的平均相位），不使用 MIDI 標註。
"""
import math

import torch


def snap_hum(hum, mask):
    """hum (B, T, 3)、mask (B, T) bool -> 同形狀；吸附後再減掉自己的中位數。"""
    rel, v = hum[..., 0].float(), (hum[..., 1] > 0) & mask.bool()
    ang = 2 * math.pi * rel
    off = torch.atan2((torch.sin(ang) * v).sum(1), (torch.cos(ang) * v).sum(1)) / (2 * math.pi)
    s = (rel - off[:, None]).round()
    med = torch.where(v, s, torch.nan).nanmedian(1).values.nan_to_num(0.0)
    out = hum.clone()
    out[..., 0] = torch.where(v, s - med[:, None], 0.0).to(hum.dtype)
    return out
