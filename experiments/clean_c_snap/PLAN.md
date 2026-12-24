# clean_c + 推論前吸附：事先訂好的規則（2026-12-17，看到 clean_c 的吸附結果之前寫下）

不重訓、不改模型；只在推論前用 dataloader/hum_snap.py 把哼唱音高吸附到半音。評估程式、配對、seed 同 experiments/clean_c。

- 先跑 VALID（200 段）。clean_c+snap 的 hum_acc 高於 clean_c，才跑 TEST 一次。
- 主要比較：clean_c+snap − clean_c。次要：clean_c+snap − none+snap、none+snap − none。
- 判定：以曲目為單位的 95% CI 不含 0 且 3 個 seed 同方向。
- 已知：none+snap 在 TEST 上先前看過（0.444），所以次要比較不是全新的證據。
