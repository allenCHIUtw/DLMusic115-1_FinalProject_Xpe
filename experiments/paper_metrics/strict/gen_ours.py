"""v5a2、v5a3 補回挖空的 4 小節。輸入條件（都是同一組測試段落）：
    mel    只給前後各 6 小節的旋律（伴奏換成 MASK、和弦與哼唱關閉）：和論文、外部模型的輸入相同
    ctx    旋律＋前後文伴奏
    chord  ctx＋A 曲和弦
    hum    chord＋模擬哼唱（A 曲原旋律移植真人錄音的誤差）
_t1 = 溫度 1.0（其餘是專案預設 0.2）；MaskGIT 10 輪。

    python gen_ours.py --v5a2 … --v5a3 … --seeds 0 1 2
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import common as C
import evaluate_v5 as E
from src.generate_v5a3 import infill

RUNS = {"mel": (1, False, False, 0.2), "mel_t1": (1, False, False, 1.0), "ctx": (0, False, False, 0.2), "ctx_t1": (0, False, False, 1.0),
        "chord": (0, True, False, 0.2), "hum": (0, True, True, 0.2)}

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--v5a2", type=Path, required=True)
p.add_argument("--v5a3", type=Path, required=True)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--runs", nargs="+", default=list(RUNS))
a = p.parse_args()
W, X, songs = C.testset()
bank = E.ErrorBank(E.load_records("TRAIN")) if "hum" in a.runs else None
for name, path in (("v5a2", a.v5a2), ("v5a3", a.v5a3)):
    model, ck = E.load_model(path, E.DEV)
    for tag in a.runs:
        acc, chord, hum, temp = RUNS[tag]
        ds = E.POP909FreeHum("val", dataset="pop909_cl", chord_path=ck.get("chord_path", "bar"), cond="free:0", K=model.hum_k, mask_bars=(4,), sigma=1.0,
                             theta=ck["theta"], bank=bank if hum else None, bank_p=1.0 if hum else 0.0, weights=tuple(ck["weights"]), acc_drop=acc)
        ds.items = [(*w, (C.PAST, C.GAP)) for w in W]                      # 換成固定的測試段落
        batches = [{k: v.to(E.DEV) for k, v in b.items()} for b in torch.utils.data.DataLoader(ds, 64)]
        assert all((b["target"].cpu().numpy() == X[i * 64:i * 64 + 64]).all() for i, b in enumerate(batches))
        assert all(b["mask"][:, C.LO:C.HI].all() and b["mask"].sum(1).eq(C.HI - C.LO).all() for b in batches)
        for s in a.seeds:
            g = torch.Generator(E.DEV).manual_seed(s)
            G = np.concatenate([infill(model, b, chord, hum, temp, g, 10)[:, C.LO:C.HI].cpu().numpy() for b in batches])
            C.save(f"{name}_{tag}", s, G[..., 0])
            if not acc:
                (C.OUT / "gen_full").mkdir(exist_ok=True)
                np.save(C.OUT / "gen_full" / f"{name}_{tag}_s{s}.npy", G.astype(np.int16))
