# 乾淨哼唱 + C：事先訂好的規則（2026-12-16，看到任何結果之前寫下）

問題：真人哼唱樣本 (C) 進入訓練時，POP909 那一半的哼唱要不要加走音？

| 條件 | POP909 的哼唱 | 真人樣本 (C) | 設定 |
|---|---|---|---|
| clean_c | 乾淨 | 有 | `--theta none.json --bank-p 0 --sigma-max 0` |
| only_c | 擬合 θ，σ ~ U(0, 2) | 有 | `--theta fitted.json --bank-p 0` |
| a_c | 一半真實誤差移植 (A)、一半同 only_c | 有 | `--theta fitted.json`（上游主模型 v3.5） |
| none、fitted | 乾淨／擬合 θ | 無 | 沿用 experiments/hum_noise 的模型 |

- 各 3 個 seed，其餘用 train_v35.py 預設（φ_rel、λ=0.5、μ=0.5），不加 MIDI 增強。C 用 HumTrans TRAIN 全部。
- clean_c 用 none.json 而不是只設 `--sigma-max 0`：train_v35 的 val 固定 σ=1，用擬合 θ 等於拿走音資料挑乾淨模型。
  這樣 clean_c 和 none 只差 C。各條件因此用自己的 POP909 val 早停（和 hum_noise 相同），不用真人哼唱挑模型。
- 主要指標：hum_acc（真人哼唱，和弦＋哼唱），HumTrans TEST 769 段，和 hum_noise 同一批配對。
- 主要比較：clean_c − only_c、clean_c − a_c。次要：clean_c − none、only_c − fitted（C 的效果）、a_c − only_c（A 的效果）。
- 統計：3 個 seed 先合併，以曲目（25 首）為單位 bootstrap 95% CI；CI 不含 0 且 3 個 seed 同方向才說「有差」。
- 同時看和弦音比例與接縫跳進。VALID（原本的 200 段）也列出，供之後選設定用；這次不選設定。
- 限制：TEST 在前面的實驗已看過（none、fitted）；HumTrans 的格點對齊用了標註；TRAIN 與 TEST 曲目不重疊但歌手相同。
