# v3.5（v3_h）：真人哼唱進入訓練

對應架構圖 `hum_chord_infilling_v3_h.png`（原始檔 `hum_chord_infilling_v3_h.html`，用 headless Firefox 輸出）。

## 為什麼要做

v3 訓練時的哼唱 100% 是 g(POP909 旋律; θ_g, σ)。HumTrans 只用來擬合 θ_g 的 14 個數字，
模型從沒看過真人哼唱，「哼唱補全」的主張因此站不住。v3.5 讓真人哼唱用兩種方式進入訓練，
**模型架構、和弦編碼、風格 loss、抽樣方式、checkpoint 格式都不變**，所以可以直接跟 v3 比。

| | v3 | v3.5 |
|---|---|---|
| POP909 的哼唱 | 100% 來自 g(θ, σ) | 機率 `--bank-p`（0.5）改用 **(A) 真實誤差移植**，其餘來自 g |
| 真人哼唱樣本 | 不進訓練 | **(C) HumTrans TRAIN 直接進訓練**，只算旋律 CE，權重 `--real-w`（μ = 0.5） |
| 選模型 | POP909 val L_CE（g, σ=1） | 相同 |
| 新的監看指標 | 無 | HumTrans VALID 的 ΔNLL_mel^real（有／無真人哼唱的旋律 NLL 差） |

總損失：L = L_CE^POP + λ(τ) L_style + μ L_real，
L_real = −(1/|M_h|) Σ_{t∈M_h} log p_t^mel(y_t | y_M̄, h^real)。

- **(A) 誤差移植**（`dataloader/humtrans_v35.py: ErrorBank`）：在 HumTrans TRAIN 上把真人格點和 MIDI 逐音對齊，
  記下每個音的音高偏差 e_j = π − P_j − δ_r（δ_r 是整段中位偏移）、起音位置、音後拖長／換氣。
  移植到 POP909 時，從同一段錄音依序取記錄（保留跨音符漂移），在接下來 4 個記錄中選長度最接近的，依長度伸縮。
- **(C) 真人哼唱樣本**（`HumTransInfilling`）：8 小節視窗、遮 2 或 4 小節旋律，前後文只有旋律，
  伴奏三個 stream 全為 MASK，和弦關掉，哼唱是真人哼唱。HumTrans 錄音中位數約 68 格（4 小節），所以多半是遮 2 小節。

## 切分

HumTrans 官方切分以旋律為單位（TRAIN 450／VALID 25／TEST 25 首，彼此沒有重疊；歌手有重疊）。
誤差庫與 (C) 只用 TRAIN；VALID 只監看；TEST 只給 `src/real_hum_v3.py`。`--build` 拒絕處理 TEST。

## 指令

```bash
conda activate env01
python dataloader/humtrans_v35.py --build --jobs 16       # pYIN + 格點化 TRAIN、VALID → ~/.cache/humtrans_v35/（約 50 分鐘）
python dataloader/humtrans_v35.py                          # 自我檢查：誤差庫統計、移植 vs 真人 vs g
T=runs/hum_fit_v3/fit.json
python src/train_v35.py --chord rel --theta $T                 # ④ A + C（主模型）
python src/train_v35.py --chord rel --theta $T --real-w 0      # ② 只有 A
python src/train_v35.py --chord rel --theta $T --bank-p 0      # ③ 只有 C
# ① 就是 v3 的 runs/v3_rel_lam0.5_s0_thfit
python src/real_hum_v3.py runs/v35_rel_lam0.5_bank0.5_real0.5_s0_thfit --fit $T --n 100   # 主要指標 hum_acc，v3 = 0.304
python src/validate_v3.py --rel runs/v35_rel_lam0.5_bank0.5_real0.5_s0_thfit ... --split test   # POP909 上不能變差
```

輸出資料夾：`runs/v35_<chord>_lam<λ>_bank<p>_real<μ>_s<seed>[_thfit]/`。
`~/.cache/humtrans_v35/` 中同一個切分有多個快取時，預設取最大的（`*_n200.pkl` 是小量試跑）。

## 已驗證

- 200 段小量測試：移植哼唱的有聲比例、每個音的起音數、相鄰格音高跳動，都和真人同量級（g 的起音數與抖動略高）。
- 30 步煙霧測試通過。初期 val 上 g 與移植的 CE 相同，是因為 cross-attention 閘門 tanh(α) 還接近 0；已確認兩種哼唱內容不同。

## 限制（報告要寫）

- 16 分格點取自 HumTrans MIDI tempo，並用標註做 best_lag：時間對齊仍用了標註，自由速度哼唱還沒處理。
- HumTrans 沒有伴奏：(C) 只訓練旋律，伴奏只能間接受益。
- 訓練時遮罩區整段是 MASK，抽樣時由左到右填，兩者不一致（同 v3）。
- 目前每個設定只有一個 seed；比較 v3 與 v3.5 時至少要補到 3 個 seed。

# v3_AH：再加 POP909 MIDI augmentation

程式：`dataloader/augment_v35.py`（增強）、`POP909HumInfillingV35(aug=…)`、`src/train_v35.py --aug`。
只在 POP909 **訓練**批次做；val／test、HumTrans (C) 一律不增強（已驗證開了 aug，val 樣本和 v3 逐位元相同）。

| | 圖 v3_AH | 實作 | 原因 |
|---|---|---|---|
| 移調 | k ∈ −5..+6 | 同；每個視窗均勻抽 | |
| 力度 | ⌊s·vel⌋ | `bin(clip(s·v̄,1,127))`，v̄ = 這格原始平均力度 | 對分級後的 token 乘 s 會跑出 8 = NONE |
| 和弦 | | root、tonic +k，quality、mode 不變 | `--chord rel` 對移調不變，只有 abs 看得到差別 |
| H2 | | 只抽「移調後整個視窗都不在留出調」的 k | 否則留出的調在訓練時就出現了；實測 2000 個視窗 0 個違反，每個視窗中位 10／12 個 k 可用 |
| 聲部 | | `--aug-mode token`（預設）：k=0 切好聲部再整體移 | 見下 |

**聲部切分是這一版最需要寫進報告的取捨。** BASS_MAX=55 是絕對門檻，而 POP909 的伴奏大量落在 G3 附近：

- `retok`（移調後重新切）：bass 起音數在 k=−5 是 k=0 的 1.66 倍，k=+6 只剩 0.54 倍。同一首歌換個調，bass 線就換了。
- `token`（預設）：bass 起音數不變，但 k=+6 時 46% 的 bass 起音 ≥ 55，這在 val／test 不會出現；往下移調為 0%。

兩者都有代價。選 token，是因為它只是把 bass 連同整首歌一起移高，和前後文一致；retok 改的則是「哪些音算 bass」這個標註本身。
要更保守可以用 `--transpose -5 2` 之類偏向往下的範圍（待驗證）。

```bash
python dataloader/augment_v35.py --build          # 12 種移調快取（約 30 秒，112 MB），並檢查 k=0 與 v3 相同
T=runs/hum_fit_v3/fit.json
python src/train_v35.py --chord rel --theta $T --aug                       # v3_AH 主模型（A + C + aug）
python src/train_v35.py --chord rel --theta $T --aug --aug-mode retok      # 聲部切分對照
python src/train_v35.py --chord abs --theta $T --aug --holdout-keys 1 6    # H2 的 abs × aug 格
```

報告的比較要分開：v3.5（A+C）對 v3 看「真人哼唱進訓練」，v3_AH 對 v3.5 看「augmentation」。
只拿 v3_AH 對 v3 比，就分不出效果來自哪一個。
H2 的 Δ_int（圖上沒寫評估集）：只在 unseen 調的測試視窗上算，且不增強。

和圖 v3_AH 的對應：
- 圖 (D) 允許移調進留出調、H2 改看 Δ_int → `--aug-into-holdout`（預設不允許）。
- 式 (2) 的 K(x)「移調後仍在音域內」→ `--aug-range LO HI`（預設 0 127）。POP909 mel 42–98、bass 24–54，
  0–127 時 12 個 k 全部可用；21–108（鋼琴）也只有 0.12% 的視窗少一個 k。
- 圖的方框順序是「MIDI 增強 → 格點化」（= `retok`），但式 (2) 寫的是 token 層移調（= `token`，預設）。圖要擇一。
