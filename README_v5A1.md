# V5A1（Hum2Edit v5A1）— Xpe 版說明

V5A1 的規則：**只用偽哼唱訓練；HumTrans 只用來建誤差庫和測試，不回傳梯度。**
對應「Hum2Edit v5A1：訓練與推論流程」「內部 Transformer 結構」兩張圖，式號同圖上的公式表（★ = v5A1 新增或修改）。

Xpe 裡所有 V5A1 檔案都是獨立的新檔（檔名 `*_v5a1.py`，檔頭標「【V5A1】」）。v3／v3.5／v3_AH／v5 的檔案都沒有修改，
改 V5A1 不會影響其他版本。內容和 `115_1_DLmusic_Final_project_team15` 的 v5A1 相同，另外多了「哼唱來源二擇一」（第 3 節）。

---

## 1. V5A1 相對 v5 改了什麼

| 公式表 | 內容 | 參數（`src/train_v5a1.py`） |
|---|---|---|
| ★ (15) 總損失 | `L = L_CE + r_s λ(τ) · sg[L̄_CE]/sg[L̄_s] · L_s`，**移除 L_r**（HumTrans 旋律 CE）| `--r-r 0`（預設）；`--r-r 0.4` = v5，當 ablation |
| ★ (14)(17) 真人哼唱評估 | NLL_real 只在 HumTrans **TEST** 上算、不進優化器，排除和誤差庫同曲（musicID 相同）的錄音；**只記錄，best.pt 仍依 POP909 val 選** | `--real-eval auto/dh440/test/valid` |
| ★ (19) Ablation A：誤差庫的對齊 | A0-full = 原始標註、全部 13,080 段；A0／A1 = 同一子集 S（Dynamic HumTrans 的 6,827 段），用原始／修正對齊 | `--bank A0-full`（預設）／`A0`／`A1` |
| ★ (20) Ablation B：哼唱前端 φ | B0 = 原樣；B1 = 逐音半音量化 `Q(π)_t = round(median_{s∈note(t)} π_s)`。偽哼唱和真人哼唱一起套用，存進 checkpoint | `--front id`（B0）／`q`（B1） |
| ★ (21) Scaling | S 6×256、M 8×256（= v5）、L 12×512、XL 12×768 | `--size S/M/L/XL` |
| （其餘） | 共用哼唱編碼器 E_h、EMA 損失平衡、MIDI 增強、MaskGIT 推論、H5，都沿用 v5 | 同 v5 |

尚未實作：式 (20) 的 B2\*（CNN 轉譜，只在測試），需要另外接轉譜模型。

---

## 2. 檔案

| V5A1 檔案 | 複製自（team15） | 說明 |
|---|---|---|
| `Models/hum_chord_transformer_v5a1.py` | `models/hum_chord_transformer_v3.py` | 模型（E_h、bar_pos） |
| `Models/style_loss_v5a1.py` | `Models/style_loss_v3.py` | 風格 loss（只改 import） |
| `dataloader/POPloader_v5a1.py` | `dataloader/POPloader_v3.py` | POP909 視窗；`front` 參數 |
| `dataloader/hum_degrade_v5a1.py` | `dataloader/hum_degrade_v3.py` | 參數化退化 D；`hum_front()`（φ） |
| `dataloader/augment_v5a1.py` | `dataloader/augment_v35.py` | MIDI 增強；快取 `aug_v5a1_*.pkl` |
| `dataloader/humtrans_audio_v5a1.py` | `dataloader/humtrans_v3.py` | pYIN、格點化；`hum_grid(fix_notes=)`（A1） |
| `dataloader/dynamic_humtrans_v5a1.py` | `dataloader/dynamic_humtrans.py` | 讀 Dynamic HumTrans 修正標註 |
| `dataloader/hum_data_v5a1.py` | `dataloader/humtrans_v35.py` | 誤差庫、快取、`as_hum_src()`（第 3 節） |
| `src/train_v5a1.py` | `src/train_v35.py` | 訓練 |
| `src/validate_v5a1.py`、`src/real_hum_v5a1.py` | 同名 v3 檔 | 評估（`--rounds` 預設 10） |
| `src/generate_v5a1.py`、`src/demo_v5a1.py`、`src/demo_simple_v5a1.py` | 同名 v3／v5 檔 | 試聽、demo |
| `analysis/h2_interaction_v5a1.py` | `analysis/h2_interaction_v35.py` | Δ_int |

仍共用、V5A1 沒改的基礎模組：`dataloader/POPloader.py`、`Models/simple_transformer.py`、`src/validate.py`、`analysis/hum_f0.py`。
要改這些時，請先複製成 `_v5a1` 版本再改。

快取：
- POP909 主快取和 v3 共用（`~/.cache/pop909_infilling/v3_*.pt`，格式相同）。
- MIDI 增強快取獨立（`aug_v5a1_*.pkl`）。
- HumTrans 快取預設和 v3.5 共用 `~/.cache/humtrans_v35`（格式相同，重建很久）；要分開時設 `HUMTRANS_V5A1_CACHE`。

---

## 3. 哼唱來源：pYIN 和 HumTrans 二擇一（實驗用）

`--hum-src` 決定「真人哼唱」用哪一種表示，**兩者只能選一個**，整條流程一起換：誤差庫、NLL_real 評估集、v5 的真人樣本，
以及推論腳本（預設沿用 checkpoint 裡存的值，也可以用 `--hum-src` 覆寫）。

| | `pyin`（預設） | `humtrans` |
|---|---|---|
| 哼唱從哪來 | 真人錄音 → pYIN 音高追蹤 → 量化到 16 分格 | 直接用 HumTrans 的 **MIDI 標註**當哼唱 |
| 含哪些誤差 | 人唱的誤差（走音、漂移、節奏）＋ 音高追蹤的誤差（八度錯、漏偵測）＋ 對齊誤差 | 沒有誤差：等於「完美轉譜」 |
| 誤差庫 𝔅 | 真人偏差，移植後是「像真人」的哼唱 | 偏差全為 0，移植出來就是乾淨旋律（偽哼唱只剩參數化退化 D 有誤差） |
| 能回答的問題 | 實際使用時的表現 | 如果轉譜完美，上限在哪裡 |

怎麼做實驗：
- **同一個模型、換測試來源**（不用重訓）：
  `real_hum_v5a1.py --hum-src pyin` 對 `--hum-src humtrans`。
  兩者的差距 = 音高追蹤＋人唱誤差的代價。兩種來源用的是同一批區段（區段一律用 pYIN 挑），所以可以直接比。
- **換訓練來源**：`train_v5a1.py --hum-src pyin` 對 `--hum-src humtrans`，再各自用兩種來源測，就是 2×2 的設計。

解讀時要注意：
1. 在 HumTrans 上評估時，`humtrans` 哼唱就是目標旋律本身的輪廓，NLL_real 一定很低。它是**上限（oracle）**，不是實際表現，報告不能拿它當主結果。
2. HumTrans 的 MIDI 是歌手跟著唱的樂譜，不是歌手實際唱出的音高。所以 `humtrans` 代表「想唱的旋律」，`pyin` 代表「實際唱出來、再被追蹤到的旋律」。
3. 用 `humtrans` 訓練的模型，推論時遇到使用者自己的錄音並沒有 MIDI。`demo_simple_v5a1.py` 會改用 pYIN＋逐音半音量化（φ = q）近似，並印出警告；這不是完美轉譜。
4. run 名稱會多一個 `_hmidi`，checkpoint 存 `hum_src`。

---

## 4. 指令

```bash
conda activate env01                 # 需要 tensorboard、librosa、mido
cd /home/r14942135/projects/DLMusic115-1_FinalProject_Xpe
T=runs/hum_fit_v3/fit.json; mkdir -p runs/logs

# 0. 快取（一次）
python dataloader/augment_v5a1.py --build --jobs 16                      # V5A1 自己的 MIDI 增強快取
python dataloader/hum_data_v5a1.py --build --splits TEST --jobs 16       # HumTrans TEST（TRAIN、VALID 已有就不用）
git clone --depth 1 https://github.com/shubham-gupta-30/humming_transcription ~/data/r14942135_private/DynamicHumTrans
python dataloader/dynamic_humtrans_v5a1.py                               # 檢查：段數、時間單位、殘差
python dataloader/hum_data_v5a1.py --build --align dh --splits TRAIN TEST --jobs 16

# 1. V5A1 主模型
nohup python src/train_v5a1.py --chord rel --theta $T --aug > runs/logs/v5a1_main.log 2>&1 &

# 2. Ablation（建議也用 nohup … & 背景跑）
python src/train_v5a1.py --chord rel --theta $T --aug --bank A0            # A：子集 S、原始對齊
python src/train_v5a1.py --chord rel --theta $T --aug --bank A1            # A：子集 S、Dynamic HumTrans 對齊
python src/train_v5a1.py --chord rel --theta $T --aug --front q            # B1：逐音半音量化
python src/train_v5a1.py --chord rel --theta $T --aug --hum-src humtrans   # 哼唱來源改 HumTrans MIDI
python src/train_v5a1.py --chord rel --theta $T --aug --r-r 0.4            # v5（HumTrans 旋律 CE 進訓練）
python src/train_v5a1.py --chord rel --theta $T --aug --size S             # Scaling：S／L／XL
python src/train_v5a1.py --chord abs --theta $T --aug                     # 絕對和弦（H1、H3、H5）

# 3. 評估
R=runs/v5a1_rel_M_h2_rs0.1_bankA0-full-0.5_s0_aug_thfit
python src/validate_v5a1.py --rel $R --fit $T --split test
python src/real_hum_v5a1.py $R --fit $T --subset dh                       # 沿用 checkpoint 的哼唱來源
python src/real_hum_v5a1.py $R --fit $T --subset dh --hum-src humtrans    # 同一模型改用 MIDI 哼唱（上限）
python src/eval_real_nll_v5a1.py $R --hum-src both                         # 不重訓重算 NLL_real（有／無哼唱、gain、acc、曲目 bootstrap CI）
python src/eval_real_nll_v5a1.py $R --hum-src both --set test              # 官方 TEST 769 段、原始對齊
python src/demo_v5a1.py $R --fit $T                                       # → runs/demo_v5a1/index.html
python src/demo_simple_v5a1.py $R --song 050 --bar 20 --bars 4 --hum my_hum.wav
```

`dynamic_humtrans_v5a1.py` 的檢查應該看到：
- TRAIN 6,827 段、TEST 440 段（Dynamic HumTrans 論文 2.1 節的數字）；
- 時間單位是 44.1 kHz 取樣點（scale = 1/44100，依原作者 `loader.py`）。修正後起音和原始 MIDI 起音的中位差約 235 ms，這是 HumTrans MIDI 本身和音檔的整體位移，屬正常。

---

## 5. 已知限制與待確認

- **2026-12-19 修正**：舊版從 MIDI 起音推估時間單位，得到 2.19e-5 秒/索引（比 1/44100 小 3.3%），使 `_dh` 快取的哼唱和音符錯位（TEST 0 位移音高吻合率 0.497；修正後 0.721，原始對齊 0.795）。12/19 以前用 `_dh` 快取得到的結果都要重跑：`--real-eval dh440` 的 real mel NLL、`--bank A1`。
- **「官方 split 同曲洩漏」**：用官方 `train_valid_test_keys.json` 檢查，TRAIN／VALID／TEST 之間 musicID 重疊 0；以旋律音程 8-gram 比對、重疊超過 50% 的片段也是 0。所以排除同曲目前一段都不會排掉，只是預防措施（待確認是否有其他形式的洩漏）。
- **B2\*（CNN 轉譜）** 未實作。
- **NLL_real 每個 epoch 都會在 TEST 上算**：只記錄，不可以拿來選模型或提早停止，否則等於偷看測試集。
