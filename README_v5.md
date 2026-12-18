# v5（Hum2Edit v5：v3_AH ＋ 共用哼唱編碼器）

對應「Hum2Edit v5：訓練與推論流程」「內部 Transformer 結構」兩張圖，式號同圖上的公式表。
v5 的腳本全部是獨立的新檔（`*_v5.py`），v3／v3.5／v3_AH 的檔案沒有任何修改，改 v5 不會影響舊版。

## 檔案

| v5 檔案 | 複製自 | v5 新增 |
|---|---|---|
| `Models/hum_chord_transformer_v5.py` | `Models/hum_chord_transformer_v3.py` | 共用哼唱編碼器 E_h（`hum_layers`）、小節內位置（`bar_pos`） |
| `dataloader/hum_data_v5.py` | `dataloader/humtrans_v35.py` | `HumTransInfilling(transpose=…)` |
| `dataloader/humtrans_audio_v5.py` | `dataloader/humtrans_v3.py` | `hum_from_audio()`；`extract_f0(cache=False)` 給使用者錄音用 |
| `dataloader/augment_v5.py` | `dataloader/augment_v35.py` | 快取改名 `aug_v5_*.pkl`，與 v3_AH 分開 |
| `src/train_v5.py` | `src/train_v35.py` | EMA 損失平衡、`--reveal`、`--real-transpose` 等；`evaluate()` 已搬進來 |
| `src/generate_v5.py` | `src/generate_v3.py` | MaskGIT 補全 `infill(rounds=R)` |
| `src/validate_v5.py` | `src/validate_v3.py` | H5；NLL 拆出 bass、harm |
| `src/real_hum_v5.py`、`src/demo_v5.py` | 同名 v3 檔 | `--rounds` |
| `src/demo_simple_v5.py` | （新） | 指定歌曲與小節，用自己的錄音補回 |

推論腳本的 `--rounds` 預設是 10（MaskGIT）；`--rounds 0` 是 v3 的由左到右。

仍然共用、v5 沒有改的基礎模組：`dataloader/POPloader.py`、`POPloader_v3.py`（資料格式與 POP909 快取）、
`hum_degrade_v3.py`（θ_g 與擬哼唱）、`Models/simple_transformer.py`、`Models/style_loss_v3.py`、
`src/validate.py`（統計工具）、`analysis/hum_f0.py`。要改這些時，請先複製成 v5 版本再改。

快取：HumTrans 快取預設與 v3.5 共用 `~/.cache/humtrans_v35`（格式相同，重建約 50 分鐘）；
v5 若改了格式，設環境變數 `HUMTRANS_V5_CACHE` 指到新資料夾再 `--build`。

## 圖與程式的對應

| 圖上的項目 | 程式 | 參數 |
|---|---|---|
| 式 (2) MIDI 增強：MIDI 音符層移調後再格點化 | `dataloader/augment_v5.py` | `--aug`（預設 `--aug-mode retok`） |
| 式 (3) HumTrans 增強（選做） | `HumTransInfilling(transpose=…)` | `--real-transpose -5 6` |
| 式 (5) 小節內位置（選做） | `HumChordTransformer(bar_pos=True)` | `--bar-pos` |
| 式 (10) 共用哼唱編碼器 E_h，2～4 層雙向 | `HumEncoder(layers=…)` | `--hum-layers 2`（預設） |
| 式 (15) 總損失：以 CE 為基準的 EMA 比例歸一 | `src/train_v5.py` | `--balance ema --r-s 0.1 --r-r 0.4 --ema 0.99`（預設） |
| 式 (16) MaskGIT 式逐步填補 | `src/generate_v5.py: infill(rounds=R)` | 推論腳本的 `--rounds R` |
| 式 (18) 和弦 × 哼唱開關，逐 stream | `src/validate_v5.py` 的 H5 | — |
| 圖 (B) 使用者哼唱 → B 段格點 | `dataloader/humtrans_audio_v5.py: hum_from_audio()` | — |

圖上沒有、但建議一起用：`--reveal cos`（MaskGIT 式訓練），讓訓練也看過「B 段已填一部分」的輸入。

## 指令

```bash
conda activate env01          # 需要 tensorboard；DLMusic 環境沒有裝
mkdir -p runs/logs
T=runs/hum_fit_v3/fit.json

# 快取（只要一次）
# python dataloader/hum_data_v5.py --build --jobs 16   # 已有 ~/.cache/humtrans_v35/TRAIN_pyin.pkl 就不用跑（--build 會重建）
python dataloader/augment_v5.py --build --jobs 16      # v5 自己的移調快取

# 訓練
nohup python src/train_v5.py --chord rel --theta $T --aug > runs/logs/v5_main.log 2>&1 &
nohup python src/train_v5.py --chord rel --theta $T --aug --reveal cos > runs/logs/v5_reveal.log 2>&1 &
python src/train_v5.py --chord rel --theta $T --aug --r-r 0       # 只有誤差移植
python src/train_v5.py --chord rel --theta $T --aug --bank-p 0    # 只有真人樣本
python src/train_v5.py --chord abs --theta $T --aug               # 絕對和弦（H1、H3、H5）
python src/train_v5.py --chord rel --theta $T --aug --balance fixed --hum-layers 0 --aug-mode token   # 回到 v3_AH

# 評估與試聽
R=runs/v5_rel_h2_rs0.1_rr0.4_bank0.5_s0_aug_thfit
python src/validate_v5.py --rel $R --fit $T --split test
python src/real_hum_v5.py $R --fit $T
python src/demo_v5.py $R --fit $T                                  # → runs/demo_v5/index.html

# 簡易 demo：自己哼一段補回去
python src/demo_simple_v5.py $R --song 050 --bar 20 --bars 4       # 先產生挖掉後的音檔，跟著哼
python src/demo_simple_v5.py $R --song 050 --bar 20 --bars 4 --hum my_hum.wav --hum-start 0
# → runs/demo_simple/index.html
```

v3／v3.5 的 checkpoint 也能給 v5 的推論腳本讀（`hum_layers=0`、`bar_pos=False` 是預設值）。
