# Hum2Edit 論文草稿（main.pdf）× V5A3 實作：修改清單

日期：2026-12-27
對照的程式：`Models/hum_chord_transformer_v5a3.py`、`dataloader/*_v5a3.py`、`src/train_v5a3.py`、`src/generate_v5a3.py`
對照的設定：最好那次訓練 `runs/v5a3-a2_cl_token_s0/config.json`（另有只用 POP909 的 `runs/backup_v5a3/v5a3-a2_pop_token_s0`）
範圍：論文第 2–4 頁的方法描述。§4 的前後端與 MIDI 合併是另一份程式，**沒有核對**。

分級：
- **A 必改**：描述和實作不符，或影響論文主張。
- **B 必改**：式子或超參數寫法會讓讀者誤解。
- **C 建議補**：不精確或漏寫，補上才能重現。
- **D 實驗設計**：不是寫錯，但會影響實驗章節怎麼寫。

建議改寫的英文只是起點，請負責該段的人再潤飾。

---

## A. 必改：和實作不符

### A1. 誤差庫和參數化模擬器來自 pYIN，不是 Dynamic HumTrans

**論文出處**
- 摘要：「To reduce the sim-to-real gap from Dynamic HumTrans transcriptions …」
- §2.2：「… draw on its training-split errors to build our offline error bank.」
- §3.4：「… transplanted from a Dynamic HumTrans training-split error bank …」

**實作**
- 誤差庫讀的是 HumTrans TRAIN 的 **pYIN 逐幀 f0**，而且明確排除 Dynamic HumTrans 的檔案（`_dh`）。見 `dataloader/hum_data_v5a3.py` 第 40–45 行（`load_records`）。
- 每顆音的誤差是 pYIN 音高減標註 MIDI 的差，先扣掉整段的中位數偏移。見同檔第 62–80 行（`_units`）。
- 參數化模型 θ 用 300 段 HumTrans TRAIN 錄音擬合，`runs/hum_fit_v3/fit.json` 記錄的是 `"f0": "pyin"`。
- V5A3 沒有用到 Dynamic HumTrans。它只出現在 V5A1 的一個選項裡（修正音符起訖時間）。
- 同學已確認：**推論（原型）用的是 Dynamic HumTrans 轉出的 MIDI**。所以論文的推論流程描述（§3、Figure 1、§4）是對的，要改的只有**訓練端**的描述（摘要、§2.2、§3.4）。

**影響**
- 訓練時模擬的是「逐幀 pYIN 音高」的誤差。
- 原型的輸入卻是 Dynamic HumTrans 轉出的**音符級 MIDI**，而且瀏覽器已先量化到 16 分音符（§6-2 自己也寫了）。
- 所以論文的 sim-to-real 主張，目前對的是 pYIN 路徑，不是原型實際用的路徑。
- 我們評估用的「真人哼唱」數字也是 pYIN 量的。

**修改建議**：二選一。
1. 照實寫成 pYIN，並在 Limitations 註明原型的前端不同：
   > We build the error bank from frame-level pYIN f0 tracks of the HumTrans training split, measuring per-note pitch deviations against the annotated MIDI after removing each recording's median offset. The parametric degradation model is fitted on the same pYIN tracks (300 recordings).
2. 改用 Dynamic HumTrans 重建誤差庫並重新訓練，同時補一組「Dynamic HumTrans → 16 分量化」路徑的評估。工作量大，要先討論。

---

### A2. 式 (1) 的 k\* 不是「只看 (A, C)」

**論文出處**：§3.2 寫「we estimate a global shift k\* … from the visible context (A, C) only」。

**實作**：見 `dataloader/hum_draft_v5a3.py` 第 65–93 行。
- f_pc、f_reg、f_seam 只讀 A、C 的旋律，這部分正確。
- f_chord 讀的是**遮罩區 B 裡每一格的和弦標註**（第 84–88 行）。和弦是給定的條件，不是答案，所以不算洩漏。
- 權重 w 是固定的擬合值（`W_ALIGNED`），論文沒有交代怎麼來的。
- 沒有和弦時 f_chord = 0，所以這一項是「optional」的寫法沒錯。

**建議改寫**
> We estimate a global shift k\* from the visible melody of (A, C) and, when available, the chord labels of the target span B: … The weights w are fixed, fitted once on [資料／方法，待補].

---

## B. 必改：式子或超參數會誤導

### B1. 式 (4) 的 PitchCopy 混合少了正規化

**論文**：p_final(p | t) = (1 − g_t)·p_copy(p | t) + g_t·p_model(p | t)，只用於起音音高，HOLD 和 REST 直接取自 mel head。

**問題**：照這個寫法，機率總和是 1 + (1 − g)(1 − P_on)，不等於 1。

**實作**：見 `Models/hum_chord_transformer_v5a3.py` 第 180–182 行，在 log 空間用 `logaddexp` 計算。
- 先把模型分佈在 128 個起音音高內重新正規化。
- 和複製分佈混合後，再乘回原本的起音總機率 P_on。

**建議改寫**

$$
p_{\text{final}}(p\mid t)=P_{\text{on}}(t)\Big[(1-g_t)\,p_{\text{copy}}(p\mid t)+g_t\,\frac{p_{\text{model}}(p\mid t)}{P_{\text{on}}(t)}\Big],\quad
P_{\text{on}}(t)=\sum_{p'=0}^{127}p_{\text{model}}(p'\mid t)
$$

其中 HOLD 和 REST 的機率維持 p_model 的值。另外補一句：gate 是零初始化的線性層，所以 g 的初始值是 0.5。

---

### B2. 「ema=0.99」不是模型權重的 EMA

**論文**：§3.4 把 `ema=0.99, r_s=0.1, beta=1.0` 和優化器參數列在一起，讀者會以為是模型權重的 EMA。

**實作**：見 `src/train_v5a3.py` 第 363–370 行。

$$
\mathcal{L}=\mathcal{L}_{\text{CE}}+w_s\,\mathcal{L}_{\text{style}},\qquad
w_s=r_s\cdot\lambda(\tau)\cdot\frac{\overline{\mathcal{L}}_{\text{CE}}}{\overline{\mathcal{L}}_{\text{style}}}
$$

- $\overline{\cdot}$ 是損失值的指數移動平均，衰減係數 0.99。
- λ(τ) 隨訓練進度 τ 變化：τ < 15% 時是 0，之後線性上升，到 τ = 40% 時達到 1。
- r_s = 0.1 是風格損失佔 CE 的目標比例。
- **沒有**對模型權重做 EMA。

**修改**：把這條式子寫進 Objective 段落，並從優化器那一行拿掉 ema、r_s。

---

## C. 建議補：不精確或漏寫

| # | 位置 | 論文目前的寫法 | 實作／建議 | 程式位置 |
|---|---|---|---|---|
| C1 | §3.4 AR(1) 變形 | ℓ′ = ℓ·exp(η(r_i + ε_i))，r_i = ρr_{i−1} + ξ_i | 補上尺度參數：ε 乘 sd_note = 0.2；ξ 乘 sd_tempo·√(1−ρ²)，sd_tempo = 0.2、ρ = 0.8；r_0 ~ N(0, sd_tempo²)。停頓以 η·0.1 的機率插入，長度 U(1, 4) 格。**這些是暫定值，沒有從真人資料量過**（訓練時會印出警告），請揭露 | `dataloader/hum_warp_v5a3.py` 100–112；`src/train_v5a3.py` 274–275 |
| C2 | §3.4「Windows stretched beyond 1.25× are skipped」 | 接在 AR(1) 句子後面，看起來像是指變形後的伸縮 | 實際是：若原曲 B 段旋律的發聲範圍要拉長超過 1.25 倍才能填滿 16m 格，**這個遮罩位置就不抽**。和 AR(1) 無關，也不是丟掉整個視窗。建議改成「Mask positions whose voiced melody span would need to be stretched by more than 1.25× to fill the gap are excluded.」 | `dataloader/POPloader_v5a3.py` 357–369 |
| C3 | §3.2 d_j「absolute draft pitch」 | 看起來像是哼唱的絕對音高 | 實際流程：先減哼唱中位數，再去掉整體音準偏差，逐音取中位數後四捨五入，接著置中到固定基準，最後才加上 k\*。哼唱原本的絕對音高已經被丟掉，k\* 是相對這個基準的位移 | `dataloader/hum_draft_v5a3.py` 50–62 |
| C4 | §3.2 錯誤移調 | 「we inject wrong shifts k ∈ {…}」 | 改成「we add an extra offset δ ∈ {±12, ±7, ±5, ±2, ±1} to k\*」。只改草稿 d_j，哼唱特徵本來就和調無關，不受影響 | `dataloader/POPloader_v5a3.py` 437–438 |
| C5 | §3.4 條件丟棄 | 「conditioning is dropped with probability 0.15」 | 和弦和哼唱**各自獨立**以 0.15 丟棄 | `src/train_v5a3.py` 356–357 |
| C6 | §3.4 優化 | 只寫 warmup = 500 | 補上：warmup 後 cosine 衰減、梯度裁剪 1.0、bf16 混合精度、early stopping（patience 10，以驗證 CE 選 best.pt；最好的一次在第 75 epoch）、模型 12.50M 參數 | `src/train_v5a3.py` 318–321、350 |
| C7 | §3.3 哼唱編碼器 | — | 相對音高嵌入四捨五入並截在 ±24（另有一個無聲類別）；sin、cos 兩項乘上 voiced；最後接 LayerNorm；∅ token 的時間懲罰固定為 0 | `Models/hum_chord_transformer_v5a3.py` 104–132、242 |
| C8 | §3.3 和弦嵌入 | φ(c_t) | 正確。可以補：查表是 64 維，再經 W_c 投影到 256 維 | `Models/simple_transformer.py` 38–62 |
| C9 | §3.3 PitchCopy | 「an extra cross-attention」 | 是單頭點積注意力，有自己的高斯寬度，只對有聲的小段計算 | `Models/hum_chord_transformer_v5a3.py` 168–176 |
| C10 | §3.1、§3 資料集 | 「POP909 / POP909-CL」 | 實際有**兩組不同的 V5A3 權重**：只用 POP909 訓練的，和只用 POP909-CL 訓練的。請寫明論文的數字用哪一組，原型 `temp_v5a3` 載入哪一組也要確認（**待確認**） | 兩個 run 的 `config.json` |
| C11 | 參考文獻 [9] BACHI | 列在文獻但內文沒有引用 | 應該是要給「POP909-CL [?]」用的。POP909-CL 的出處是否就是 BACHI，**待確認** | — |
| C12 | 全文 | 很多 `[?]`、`Table ??`、`Figure ??` | 修好交叉引用 | — |

---

## D. 實驗設計：會影響實驗章節

### D1. 原型關掉和弦，但模型是帶和弦訓練的

§4 寫原型用 `chord_on=False`。我們在 POP909 驗證集上量過，不給和弦時：

| 指標 | 給和弦 | 不給和弦 |
|---|---|---|
| 旋律 pitch | .566 | .509 |
| 伴奏 F1 | .662 | .446 |

如果實驗章節只報給和弦的數字，就不能代表原型的表現。建議兩種都報，並標清楚原型用的是哪一種。

### D2. 原型的實際輸入路徑沒有量化證據

我們的真人哼唱評估是 pYIN 逐幀音高，原型是「Dynamic HumTrans 音符 MIDI → 16 分量化」，兩者不同（見 A1）。「pyin 部分應該沒問題」目前是推測，還沒有數字支持：模型學到的是 pYIN 逐幀誤差，實際收到的是 Dynamic HumTrans 的音符級誤差（漏音、多音、音符邊界錯），兩者的誤差型態不同。最直接的驗證：用同學的 Dynamic HumTrans 把 HumTrans VALID 的錄音轉成 MIDI，當作哼唱輸入跑 V5A3 評估，和 pYIN 路徑的數字並排比較（驗證集、同一批片段）。差距小，就能在論文寫「訓練用 pYIN 誤差，部署到 Dynamic HumTrans 仍有效」；差距大，就是 A1 方案 2 的理由。建議二選一：
- 補一組照原型路徑跑的評估；
- 在 Limitations 明確寫出這個差異。

### D3. 和其他模型比較時，要揭露資訊差異

我們的模型拿到哼唱和和弦，Polyffusion、MIDI-RWKV 等沒有。表格裡要有一欄寫明各模型用了哪些輸入，否則對其他模型不公平。

---

## E. 已確認一致（不用改）

- **表示法**
  - 四個串流詞彙 (130, 130, 4096, 9)，輸入詞彙各 +1 個 MASK；
  - T = 256，m ∈ {2, 4}；
  - √(D/4) 縮放，sinusoidal PE。
- **骨幹**
  - 8 層 Pre-LN，順序 SA → CA → FFN；
  - dim 256、8 heads、dropout 0.1；
  - tanh(α) 門控且 α₀ = 0；
  - 式 (2) 高斯時間偏好，w₀ = 4，只作用在 B 內。
- **哼唱編碼**
  - K = 4，自由時間只修頭尾、保留中間休止；
  - 每小段取 5 個點，超過一半有聲才算有聲，取中位數；
  - 特徵 [p̃ − med(p̃), v, o]，5 維 MLP，L_h = 2；
  - 前接可學的 ∅ token，完全無聲時自動關掉哼唱。
- **PitchCopy**：式 (3)，有自己的 log w_copy。
- **k\***：範圍 [−36, 36]，錯誤移調機率 0.1。
- **資料增強與哼唱模擬**
  - 增強 [−5, +6] 半音，和弦一起移調；力度 U(0.8, 1.2)；
  - 誤差庫機率 0.5，σ ~ U(0, 2)，η ~ U(0, 1)。
- **風格損失**
  - 式 (5)：E_p‖G − G\*‖² = ‖E_p[G] − G\*‖² + tr Cov(G)；
  - 節奏調變譜取 log 比較，w = 16，β = 1。
- **優化與推論**
  - AdamW，lr = 3e-4，wd = 0.01，batch = 64，80 epochs；
  - 推論 MaskGIT 10 輪、溫度 0.2，rounds = 0 時由左到右。

---

## 待確認事項彙整

1. 論文的數字和原型各用哪一組 V5A3 權重：POP909 或 POP909-CL（C10）。
2. POP909-CL 的正確引用（C11）。
3. k\* 權重 w 的擬合方法要怎麼寫（A2）。
4. A1 選哪個方案：照實寫 pYIN，還是重建誤差庫；建議先做 D2 的驗證再決定。
5. §4 原型的合併邏輯沒有核對，請負責的人自行確認。
