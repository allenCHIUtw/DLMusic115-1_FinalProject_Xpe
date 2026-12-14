# v3：哼唱＋和弦條件式 MIDI 補全＋時頻風格 loss

對應架構圖 `hum_chord_infilling_v3.png`。程式都寫好了，但 `validate_v3.py` 與 `real_hum_v3.py` 尚未實際跑過，可能還有 bug。

## 檔案

| 檔案 | 內容 |
|---|---|
| `dataloader/POPloader_v3.py` | 多軌 16 分格點化：每格 (mel, bass, harm, vel) 四個聲部；mel 與 v1 逐格相同 |
| `dataloader/hum_degrade_v3.py` | 擬哼唱退化 g(mel(x_M); θ_g, σ)，以及真人 f0 量化到 16 分格 |
| `dataloader/humtrans_v3.py` | 讀 HumTrans、pYIN 抽 f0、依 MIDI 格點對齊 |
| `Models/hum_chord_transformer_v3.py` | 圖 (B)：pre-LN，SA → tanh(α) 閘控 cross-attn → FFN，約 10.8M 參數 |
| `Models/style_loss_v3.py` | 圖 (C)：Gram＋節奏調變譜的閉式期望值（已用 Monte Carlo 驗證） |
| `analysis/fit_degrade_v3.py` | 從 HumTrans 擬合 θ_g，估計等效 σ* |
| `src/train_v3.py` | 訓練：L = L_CE + λ(τ) L_style，條件 dropout 0.15 |
| `src/validate_v3.py` | H1–H4、λ ablation、評估指標，以歌為單位 bootstrap |
| `src/generate_v3.py` | 由左到右抽樣，輸出 MIDI / WAV / 試聽網頁 |
| `src/real_hum_v3.py` | 真人哼唱測試（HumTrans TEST → POP909 test 視窗） |

## 目前狀態

- 預設 θ 的試跑模型：`runs/v3_rel_lam0.5_s0`、`runs/v3_abs_lam0.5_s0`、`runs/v3_rel_lam0_s0`（最佳 val L_CE 3.786）。只當試跑，正式結果用下面第 2 步的模型。
- 哼唱分支確認有效：σ = 1 時旋律 NLL 從 1.24 降到 0.77。伴奏 NLL 的下降隨 σ 變大而變小，符合 H4 預期。
- θ_g 擬合結果：`runs/hum_fit_v3/fit.json`，紀錄在 `runs/logs_v3/fit_degrade_v3.log`。

## 接下來要做的

1. 看擬合 log 最後的表格：真人與模擬的格點統計要接近，並記下 σ*（VALID 切分上的估計）。

2. 用擬合後的 θ 訓練 5 個正式模型（可同時跑，每個約 20–40 分鐘）：
   ```bash
   conda activate env01
   T=runs/hum_fit_v3/fit.json
   python src/train_v3.py --chord rel --theta $T
   python src/train_v3.py --chord abs --theta $T
   python src/train_v3.py --chord rel --theta $T --lam-max 0
   python src/train_v3.py --chord rel --theta $T --holdout-keys 2 6 11
   python src/train_v3.py --chord abs --theta $T --holdout-keys 2 6 11
   ```

3. 跑 H1–H4 與 λ ablation（先用 val 確認，報告數字改用 `--split test`）：
   ```bash
   python src/validate_v3.py --rel runs/v3_rel_lam0.5_s0_thfit --abs runs/v3_abs_lam0.5_s0_thfit \
     --rel-lam0 runs/v3_rel_lam0_s0_thfit \
     --rel-hold runs/v3_rel_lam0.5_s0_thfit_hold2-6-11 --abs-hold runs/v3_abs_lam0.5_s0_thfit_hold2-6-11 \
     --fit runs/hum_fit_v3/fit.json --split val
   ```

4. 真人哼唱測試與試聽頁：
   ```bash
   python src/real_hum_v3.py runs/v3_rel_lam0.5_s0_thfit --fit runs/hum_fit_v3/fit.json --n 100 --listen 6
   python src/generate_v3.py runs/v3_rel_lam0.5_s0_thfit --n 4
   ```

## 實作時做的決定（報告要寫明）

- 圖上的 RMVPE / pYIN 只實作了 pYIN（CREPE 為選項，需另裝 torchcrepe）。
- pYIN 有聲門檻改為 0.25；0.5 會漏掉約四成男聲音符。
- 輸出是四個聲部的因式分解分布：V = V_mel × V_bass × V_harm × V_vel。
- 低音聲部只取 G3（MIDI 55）以下的伴奏音；和聲聲部只記音級集合，不記八度。
- r(v) 只計起音，HOLD 不算新的啟動。
- 送進模型的哼唱音高會減掉該段哼唱自己的中位數，模型只看得到旋律走向，調性由前後文決定。
- θ_g 用模擬做格點搜尋擬合（各成分互相影響，不能直接代入量到的比例）；σ* 在 VALID 上估計，TEST 留給真人哼唱測試。
- 模型約 30 個 epoch 後開始過擬合，由 early stopping 處理。

## 環境

- HumTrans：`/home/r14942135/data/r14942135_private/HumTrans`（已解壓；`all_wav.zip` 已刪除，需要時可從 HuggingFace `dadinghh2/HumTrans` 重新下載；授權 CC BY-NC 4.0）。
- POP909：`/home/r14942135/data/r14942135_private/POP909-Dataset/POP909`（可用環境變數 `POP909_ROOT` 覆寫）。
- env01 新裝了 mido、soundfile、librosa。

## 結果（2026-12-14，test 切分，σ = σ* = 1.15）

完整數字：`runs/v3_rel_lam0.5_s0_thfit/validation_v3_test.json`（val 版本：`validation_v3_val.json`）、
真人哼唱：`runs/real_hum_v3/v3_rel_lam0.5_s0_thfit/real_hum.json`、log 在 `runs/logs_v3/`。

θ_g 擬合：TRAIN 300 段，擬合距離 2.39 → 0.156；σ* 在 VALID 200 段上估為 1.15（逐段中位數 0.40）。

| 假設 | 結果 | 是否支持 |
|---|---|---|
| H1 和弦有資訊量 | ΔNLL_c：φ_rel +0.34 [+0.29, +0.38]，φ_abs +0.40 [+0.36, +0.45]；有哼唱時也都 > 0 | 支持 |
| H2 φ_rel 較能泛化到沒看過的調 | 退化差（φ_abs − φ_rel）−0.81 [−0.94, −0.65]：φ_rel 退化更多 | **相反** |
| H3 跨調接縫 φ_rel 較好 | 接縫 NLL、和弦音比例都是 φ_abs 較好（只有 8 首歌） | **相反**（樣本少） |
| H4 哼唱降低伴奏不確定性，隨 σ 單調下降 | ΔNLL^acc 從 σ=0 的 +0.059 單調降到 σ=3 的 +0.035，σ* 處 +0.046 [+0.036, +0.056] | 支持 |
| Ablation λ > 0 | 調變譜距離 −0.031、CQT 距離 −0.019（CI 都不含 0），Gram 無差，L_CE 無差 | 部分支持 |

真人哼唱（HumTrans TEST 100 段）：生成旋律跟著哼唱的比例 0.304，無哼唱時 0.151，差 +0.15 [+0.13, +0.18]。
擬哼唱 σ* 下為 0.271，比真人低 0.03：模擬器在 σ* 略比真人難，sim-to-real 落差小。

### 要注意的地方

- **H2、H3 與預期相反**：輸出是絕對音高，φ_rel 只知道和弦相對主音的級數，模型得自己從前後文推主音；
  在留出調上推不出主音時，φ_rel 反而比 φ_abs 差。可能的修正：給 φ_rel 加上主音 token，或把輸出也改成相對音高。
- φ_abs 的和弦音比例（0.77）比 φ_rel（0.74）高，接近原曲（0.76），主表上也看得到。
- H3 只有 8 首歌，信賴區間不可信。
- 風格 loss 主要改善節奏（調變譜），Gram（和聲）幾乎沒差，L_CE 沒變差。

## 生成結果在哪

- POP909 補全試聽（擬哼唱，σ = 1.15）：`runs/listen_v3/index.html`
- 真人哼唱試聽：`runs/real_hum_v3/v3_rel_lam0.5_s0_thfit/index.html`
- 每段都有 WAV 與 MIDI（四軌：MELODY、BASS、HARM，試聽頁另有哼唱參考）。

## Demo（原曲 → 切除 → 多種哼唱補回）

```bash
python src/demo_v3.py runs/v3_rel_lam0.5_s0_thfit --fit runs/hum_fit_v3/fit.json --n 4   # --seed 換片段
```
→ `runs/demo_v3/index.html`（完整版）；展示用精簡版：`runs/demo_v3/showcase.html`（選歌曲 → 原曲 → 切除 → 選哼唱風格比較補回結果，音檔與它放在同一資料夾）。每個片段：① 原曲 ② 切除後（中段靜音）③ 五種補全（條件：和弦＋哼唱）：
乾淨哼唱 σ=0、一般哼唱 σ*=1.15、走音哼唱 σ=2.5、真人哼唱（HumTrans TEST，不同曲）、不哼（只給和弦）。
每種哼唱也附哼唱本身（擬哼唱以合成音播放，真人哼唱附原始錄音）。目前產生的是 test 歌曲 723、223、849、050。

分享用單一檔案：`python src/pack_demo_v3.py` → `runs/demo_v3/Hum-to-Inpaint_demo.html`（音檔內嵌，只傳這一個檔即可）。

## 交接給下一位（2026-12-14 狀態）

- **全部已跑完**：θ_g 擬合 → 5 個 _thfit 模型 → validate（val、test）→ 真人哼唱測試 → 兩個試聽頁 → demo。
- **正式模型**：`runs/v3_{rel,abs}_lam0.5_s0_thfit`、`runs/v3_rel_lam0_s0_thfit`、`runs/v3_{rel,abs}_lam0.5_s0_thfit_hold2-6-11`。
  `runs/v3_*_s0`（沒有 _thfit）是預設 θ 的試跑模型，可忽略。
- **v3 檔案都還沒 git commit**（含 README_v3.md、src/demo_v3.py）。`run01.sh` 是使用者自己的啟動腳本。
- **建議的下一步**：
  1. H2/H3 相反 → 試「φ_rel + 主音 token」或相對音高輸出，重跑 H2/H3。
  2. 模型約 30 epoch 後過擬合（704 首訓練歌）；非 H2 的模型可考慮移調增強。
  3. 聽測：用 `runs/demo_v3/` 與 `runs/real_hum_v3/.../index.html` 的音檔。
  4. RMVPE 尚未實作（目前只有 pYIN）。
- **已知小問題**：`runs/logs_v3/abs_thfit.log`、`rel_lam0_thfit.log` 開頭被重複啟動覆蓋過，結果不受影響。
