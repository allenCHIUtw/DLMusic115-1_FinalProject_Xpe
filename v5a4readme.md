# V5A4 說明書

V5A4 = V5A3 的網路**完全不變**（參數形狀、和弦／哼唱入口都一樣），只改三件事：

1. **訓練多兩種樣本**（要重訓）：跨曲樣本（式 53）、拿掉伴奏的樣本（式 46）。
2. **推論**（不用重訓，V5A3／V5A2 的權重直接能用）：旋律的和弦引導（式 45、50）、哼唱草稿加分（式 43、51）、每個聲部各自的溫度（式 44）、移調重排（式 40、41）。
3. **評估與診斷**：主任務評估（A 曲挖空＋B 曲真人哼唱）、誤差拆解、模擬到真人的階梯、Oracle 移調（式 36–39、48、49）。

版本規則同前：所有檔案都是 `*_v5a4`，V5A3 以前的檔案沒動。所有選擇只看驗證集；TEST 要加 `--final-test`，每個 run 只跑一次。

---

## 1. 檔案一覽

| 檔案 | 來源 | V5A4 改了什麼 |
|---|---|---|
| `Models/hum_chord_transformer_v5a4.py` | V5A3 複製 | `trunk()`、`components()`（一次拿到四個頭的原始 logits 和複製分佈）、`PitchCopy.parts()/mix()`、`ce_loss_weighted()`（每個樣本、每個聲部各自的權重）。`forward` 和 V5A3 逐位元相同 |
| `dataloader/POPloader_v5a4.py` | V5A3 複製 | `POP909FreeHum(cross_p, solo_p)`：只在 train 生效；回傳多 `mel_only`、`cross` |
| `dataloader/hum_draft_v5a4.py` | V5A3 複製 | 拆出 `quantize_draft()`；加 `oracle_k()`（式 39） |
| `dataloader/hum_data_v5a4.py` | V5A3 複製 | `--splits` 可選 TRAIN（建 HumTrans TRAIN 快取用） |
| `dataloader/` 其他 `_v5a4` | V5A3 複製 | 只改名字。快取沿用 V5A3 的（`v5a3_*`、`aug_v5a3_cl`），不用重建 |
| `src/train_v5a4.py` | V5A3 複製 | `--cross-p`、`--solo-p`；只算旋律的樣本：伴奏 CE 權重 0、不算風格損失；資料集預設 pop909_cl |
| `src/generate_v5a4.py` | V5A3 複製 | `DecodeCfg`、`infill_v5a4()`、`rerank_k()`、共用參數 `add_decode_args()`。V5A3 的 `infill()` 保留 |
| `src/eval_v5a4.py` | V5A3 複製 | 用 `infill_v5a4`；`--also-v5a3` 同時跑 V5A3 推論並算配對差 |
| `src/eval_main_v5a4.py` | **新** | 主任務評估（式 33、48） |
| `src/diag_v5a4.py` | **新** | `decomp`（36）、`ladder`（37）、`split`（38）、`oracle`（39）、`prior`（40） |
| `src/tune_v5a4.py` | **新** | 推論參數的調法（式 49） |
| `src/infer_v5a4.py`、`src/demo_v5a4.py`、`src/demo_v5a4.html` | V5A3 複製 | 接上推論參數；`--chord off` 時選 k* 也不看和弦（修掉 V5A3 的小漏洞） |
| `src/runlog_v5a4.py`、`src/compare_runs_v5a4.py` | V5A3 複製 | runlog 多 `frac_cross`、`frac_solo` 欄 |
| `run_v5a4.sh`、`runs/queue_v5a4.txt` | V5A3 複製／新 | 訓練排程與工作清單 |

沒有複製 `eval_nochord`、`eval_notef1`、`eval_rwkv`：V5A4 的 checkpoint 和 V5A3 的 model_args 相同，直接用 V5A3 版本讀即可。

---

## 2. 設計稿式子 ↔ 程式

### 訓練（要重訓）

| 式 | 內容 | 位置 |
|---|---|---|
| (53) 跨曲樣本 | 機率 ρ：遮罩區的旋律目標（和由它模擬出的哼唱）換成另一首訓練歌的 m 小節，移到 A 的調（關係大調對齊，k ∈ [−6, 5]，八度選最接近 A 前後文旋律平均的那個）。前後文、和弦都還是 A 的。只算旋律 CE | `POPloader_v5a4.py` 的 `_donor()`、`_to_key()`、`__getitem__`；`train_v5a4.py` 的權重 `w` |
| (46) 拿掉伴奏 | 機率 p_solo：前後文的 bass/harm/vel 換成 MASK（同 HumTrans 的「沒有伴奏」編碼），和弦關掉。只算旋律 CE | 同上（`no_acc`） |
| (52) 和弦交換 | 設計稿說由 (53) 取代 | **刻意不做** |
| (47) 模擬器 MMD 校準 | — | **沒做**（見第 6 節） |

### 推論（不用重訓）

每一輪 MaskGIT（`generate_v5a4.py` 的 `infill_v5a4()` → `dists()`）：

1. **旋律的和弦引導**（50）：`log p̃ = log p(h,∅) + s_c^mel·[log p(h,c) − log p(h,∅)]`；`--s-h ≠ 1` 時再加 (45) 的 `s_h` 項（多跑一次 p(∅,∅)）。
2. **音高複製**（25）：閘門與複製分佈用「和弦開」那次的。
3. **草稿加分**（43、51）：`logit(q_t) += κ0 + κ1·1[q_t ∈ 和弦音 ∪ {HOLD, REST}]`，q_t 是節奏量化後的哼唱草稿。
4. **伴奏**照常聽和弦（s_c = 1），每個聲部各自的溫度 T_k（44）。

**移調**：
- (40) 先驗 `π(k) = (n_k + α)/Σ`：`diag_v5a4.py prior` 從 HumTrans TRAIN 的 k^o 次數算，寫成 `runs/eval_v5a4/k_prior.json`；用 `--k-prior` 讀。主任務預設均勻。
- (41) 重排 `S(k) = log π(k) + wᵀf(k) + λ·mean log p_θ(q̂_t + k | 起音格)`：`rerank_k()`。
- (42) 調音偏移、逐音中位數取整：V5A3 的 base_draft 已經在做，沒改。

### 共用推論參數（eval / eval_main / diag / infer / demo 都一樣）

| 參數 | 預設（= V5A3 推論） | 意思 |
|---|---|---|
| `--temps` | 0.2 | 1 個值（四聲部共用）或 4 個值（mel bass harm vel） |
| `--s-c-mel` | 1 | 旋律的和弦引導強度；0 = 旋律完全不看和弦 |
| `--s-c-acc` | 1 | 伴奏的和弦引導（設計稿固定 1） |
| `--s-h` | 1 | 哼唱引導強度 |
| `--kappa0`、`--kappa1` | 0、0 | 草稿加分（全部格、和弦音格另外加） |
| `--lam` | 0 | 移調重排時模型分數的權重 |
| `--k-prior` | 無（均勻） | `k_prior.json` 路徑 |

全部用預設值時，`infill_v5a4` 的輸出和 V5A3 的 `infill` **完全相同**（有自我測試，第 5 節）。

---

## 3. 指令

```bash
cd /home/r14942135/projects/DLMusic115-1_FinalProject_Xpe
P=/home/r14942135/miniconda3/envs/env01/bin/python
```

### 3.1 訓練（設計稿「執行順序」，每次只動一個變因）

```bash
bash run_v5a4.sh jobs runs/queue_v5a4.txt     # 讀清單：等 GPU 空閒就跑，執行中可以往後加行
bash run_v5a4.sh status
```

`runs/queue_v5a4.txt` 目前只開一行：`v5a2 --cross-p 0.25`（產生 `runs/v5a4-a2_cl_token_cross0.25_s0`）。`--solo-p 0.15` 與種子 1、2 先註解掉，前一步有進步再打開。單獨跑也可以：

```bash
$P src/train_v5a4.py --arch v5a2 --cross-p 0.25            # 其他選項同 V5A3
```

`--solo-p` 不能和 `--acc-drop` 一起用（會檢查）。

### 3.2 診斷（只要推論，設計稿說最先做）

```bash
$P src/diag_v5a4.py decomp runs/v5a3-a2_cl_token_s0          # (36)
$P src/diag_v5a4.py ladder runs/v5a3-a2_cl_token_s0          # (37)
$P src/diag_v5a4.py split  runs/v5a3-a2_cl_token_s0          # (38)
$P src/diag_v5a4.py oracle runs/v5a3-a2_cl_token_s0          # (39)
$P src/diag_v5a4.py prior                                    # (40) → runs/eval_v5a4/k_prior.json
```

`--limit N` 只跑 N 個視窗（冒煙測試用）。輸出 `runs/eval_v5a4/diag/<子指令>/result.json`。

### 3.3 調推論參數（式 49，只用 HumTrans TRAIN × POP909_CL train，不碰驗證／測試曲目）

```bash
$P src/tune_v5a4.py runs/v5a3-a2_cl_token_s0 --pairs 512 --trials 40
```

最後會印出驗證集的確認指令（下一步）。λ 在搜尋中固定為 0（見第 5 節：λ = 1 會讓移調變差，而 J 看不出移調好壞）。

### 3.4 主任務評估（驗證集）

```bash
$P src/eval_main_v5a4.py runs/v5a3-a2_cl_token_s0 runs/v5a2_F4_rel_M_ms1.25_aug_thfit_s0 \
   --names V5A3 V5A2 --also-v5a3 --s-c-mel 0.5 --kappa0 1      # 換成 tune 選出來的值
```

輸出 `runs/eval_v5a4/main_val/result.json`、`windows.npz`。`--also-v5a3` 會列出「V5A4 推論 − V5A3 推論」的配對差與信賴區間（以歌 bootstrap）。`--no-chord` 為不給和弦的版本。

### 3.5 原本的評估、推論、demo

```bash
$P src/eval_v5a4.py runs/<run> --also-v5a3 <推論參數>          # 原 V5A3 評估，多一欄 V5A4 推論
$P src/infer_v5a4.py ... <推論參數>                            # 同 V5A3 的 infer，多推論參數
$P src/demo_v5a4.py <推論參數>                                 # 同 V5A3 的 demo
```

---

## 4. 主任務評估的指標（eval_main_v5a4）

主任務沒有「正確答案」：A 曲提供前後文、和弦、遮罩位置；B 曲提供真人哼唱（HumTrans VALID，頭尾對齊到 m 小節）。

| 指標 | 意思 | 好的方向 |
|---|---|---|
| `follow_rel` | 每格發聲音高對 B 標註旋律的正確率（最佳整段移調） | 高 |
| `follow_noteF1` | 同一格起音且音高相同的音符 F1（最佳整段移調） | 高 |
| `follow_onF` | 起音 F1 | 高 |
| `follow_contour` | 走向距離 | 低 |
| `ctr_<聲部>`、`dctr_<聲部>` | 和弦音比例（式 33）；dctr = 生成 − A 原曲 | dctr 接近 0 |
| `jsd_<聲部>` | 相對根音音級分佈和 A 原曲的 JSD（式 48） | 低 |
| `jump`、`notes` | 接縫兩側音程差、每小節旋律音數 | 接近 A 原曲 |

另外列「直接貼哼唱」基準：節奏量化後的哼唱（同一個 k*）直接當旋律、沒有伴奏。

限制：
- B 和 A 不同調，follow 指標一律取最佳整段移調，**會偏樂觀**，而且看不出 k* 選錯（絕對音高的問題請看 `diag oracle`）。
- 設計稿的門檻（hum-follow F1 ≥ .303、和弦比例差 ≤ .030、FMD ≤ 23.9、seam ≤ 3.58）**只當參考印出來**。這些數字原本怎麼定義、在哪個資料上算的 **待確認**，和這裡的指標不一定同一個定義。
- FMD 沒做（需要另外的音樂嵌入模型）。

---

## 5. 已驗證的事（全部是驗證集或冒煙測試）

**程式正確性**
- 模型自我測試 24 項全過：`components + mix` 和 `forward` 相同；權重全 1 時 `ce_loss_weighted = ce_loss`；只算旋律的樣本旋律損失不變、伴奏變小。
- 資料自我測試（`$P dataloader/POPloader_v5a4.py --v5a4 --cl`）全過：cross = solo = 0 時和 V5A3 逐筆相同（val、train 都是）；跨曲樣本 100% 找得到供體；前後文不變；在調內比例 0.98；音域差 2.8 半音；solo 正確；val 不受影響。
- 推論自我測試（`$P src/generate_v5a4.py --selftest runs/v5a3-a2_cl_token_s0`）全過：預設參數 = V5A3 推論（和弦開關都是）；κ0 = 30 時旋律 100% 等於草稿；均勻先驗且 λ = 0 時 k 等於規則 k*。
- 回歸：`eval_v5a3` 與 `eval_v5a4`（預設參數）在 64 個 CL 視窗、free:0.5 上數字完全相同（V5A3 pitch .527、rel .570、onF .835）。
- 訓練冒煙 20 步（cross 0.25、solo 0.15）可跑；實際比例 frac_cross .264、frac_solo .115；runlog、清單、`bash -n` 都正常。

**冒煙測試的初步數字（只有 64 個視窗，不能當結論）**

主任務，推論參數 s_c^mel 0.5、κ0 1、λ 1，「V5A4 推論 − V5A3 推論」：

| 模型 | follow_rel | follow_noteF1 | dctr_melody |
|---|---|---|---|
| V5A3 CL | +.129 [+.086, +.180] | +.140 | −.136 |
| V5A2 | +.160 | — | −.120 |

直接貼哼唱的 follow_rel 是 .693。跟哼唱跟得更緊，代價是旋律的和弦音比例下降（這正是 tune 的 J_mel 要權衡的）。

診斷（V5A3 CL，64 個 HumTrans VALID 段落，free:0）：
- (36) 1 − A = .667 = (1−R_q) .412 + (R_q−R_f) .076 + (R_f−A_f) .179：最大的誤差是「模型本身跟不上量化草稿」，其次是移調。
- (38) A(0,0) .565、A(1,0) .370、A(0,1) .450、A(1,1) .318：音高誤差造成的損失（.195）大於時間誤差（.115）。
- (39) A(k*) .318、A(k^o) .467、G_k +.148 [+.080, +.216]；規則 k* 選對 46.9%、四五度錯 21.9%、其他 31.2%。移調還有很大空間。
- (37) A0 .575 → A1 .515（拿掉和弦 −.060）→ A2 .412（拿掉伴奏 −.103）→ A3 .317（換到 HumTrans 歌 −.095，不同歌，不是配對差）→ A4 .318（模擬→真人 −.001）。真人哼唱和模擬哼唱幾乎沒差距，所以 (47) 的 MMD 校準優先度低。
- **λ = 1 的移調重排反而變差**：A(k*) .318 → .161，選對 46.9% → 25.0%。模型分數 `log p_θ(q̂+k)` 偏好的 k 不是正確的那個（原因待確認，可能是模型只看到已移調的哼唱，對 k 的分辨力不足）。**目前建議 λ = 0**；上面主任務的 λ = 1 數字不受影響是因為 follow 指標取最佳整段移調。
- prior 冒煙（4,000 個 TRAIN 視窗）：最常見的 k^o 是 +4（13.2%）、+2（11.0%）。

---

## 6. 暫定的選擇與沒做的事

**暫定（設計稿沒給數字或定義，我自己選的）**
- ρ = 0.25、p_solo = 0.15。
- tune 的目標：`J_mel = noteF1 − 5·max(0, |dctr_melody| − 0.03)`、`J_acc = −(|dctr_bass| + |dctr_harm|)`。
- follow 指標的定義（最佳整段移調、同一格起音）。
- 跨曲樣本的移調方式（關係大調對齊、k ∈ [−6, 5]、八度貼近 A 的前後文）。

**沒做**
- (47) 模擬器 MMD 校準：沒實作。上面的階梯顯示模擬→真人只差 .001，優先度低。
- (52) 和弦交換：設計稿說由 (53) 取代，刻意不做。
- FMD、聽測。
- 完整規模的診斷、prior、tune、主任務評估：只跑過冒煙測試。
- 任何訓練：還沒開始，清單在 `runs/queue_v5a4.txt`。
