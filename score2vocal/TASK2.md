# Task 2　從樂器旋律產生合成人聲與遮罩條件

本階段在 `score2vocal` 內訓練、合成與驗證。執行合成不需要 v35、PyTorch 或真人校正表。原來的 `python -m score2vocal` 維持規則式行為。新入口 `python -m score2vocal.task2` 指定 `--model` 才使用訓練結果。

## 本機試聽

以下指令從 `score2vocal/` 執行。Python 套件見 `requirements.txt`。音訊輸出需要 TiMidity++ 與 FluidR3_GM.sf2，只匯出控制曲線與格點可加 `--renderer none`。

```bash
.venv/bin/python -m score2vocal.task2 examples/piano.mid --source piano \
  --bars 4 --model outputs/task2/model/pitch.json --out outputs/task2/piano_4
.venv/bin/python -m score2vocal.task2 examples/violin.mid --source violin \
  --model outputs/task2/model/pitch.json --out outputs/task2/violin
.venv/bin/python -m score2vocal.task2 examples/trumpet.mid --source trumpet \
  --model outputs/task2/model/pitch.json --out outputs/task2/trumpet
```

WAV 入口使用額外的 Basic Pitch CLI 與 TFLite。可透過環境變數 `BASIC_PITCH` 指定執行檔。本機範例由上述 MIDI 用 TiMidity++ 演奏，速度 90 BPM，第一拍在第 0 秒。

```bash
export BASIC_PITCH="$HOME/miniconda3/envs/ss-nt-mpe-rc/bin/basic-pitch"
.venv/bin/python -m score2vocal.task2 outputs/task2/piano/instrument.wav \
  --source piano --bpm 90 --model outputs/task2/model/pitch.json --out outputs/task2/piano_wav
```

## 資料流與時間位置

1. 樂器譜直接讀取音符。WAV 先將 Basic Pitch 的音符秒數依 BPM 轉成十六分音符格點。多軌 MIDI 可用 `--part` 指定旋律。
2. 取單聲部旋律、移到目標音域、合併過短音符並安排換氣。用訓練後的音高模型預測音頭和音尾的音高偏移。
3. `vocal.wav` 是全譜合成試聽，`vocal.mid` 保留節奏，`vocal_expr.mid` 包含 pitch bend。以同一條 `f0_soprano.csv` 曲線配合譜面起音產生格點，無須對 WAV 再估音高。合成路徑延遲固定為 0 秒。
4. `--start-beat` 從來源譜第幾拍開始讀取，單位是四分音符。每格的秒數由譜面速度表決定。每格至少一半幀有聲才取音高中位數。靜音轉有聲、音高變化達 0.75 半音、或譜面有新音符時標為起音。跨入缺口的延音保留前一格資訊。
5. `--mask-bar` 控制放入目標視窗的起始小節。兩個位置參數都從 0 算，彼此獨立。預設把來源前 2 小節寫到目標第 8、9 小節。支援 4/4 拍的 2 或 4 小節。

| input.npz 欄位 | 型別與形狀 | 用途 |
|---|---|---|
| hum | float32 [256, 3] | 依序為缺口內有聲音高減中位數、有聲、起音。遮罩外全零 |
| mask | bool [256] | 連續 32 或 64 格為 True |
| edges | float64 [33] 或 [65] | 來源格點邊界秒數，包含終點 |

這份檔案只提供旋律條件與位置。日後接入時，目標段落的上下文、和弦、被遮住的 token 仍由主模型資料載入器提供。可直接呼叫 `task2.condition(*vocal_frames(out, voice), mask, start_beat)` 傳入實際布林遮罩。

## 訓練與驗證

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m score2vocal.train_pitch \
  --calibration ../runs/align_calib/calib.json
.venv/bin/python -m pytest -q
V35_GRID=../dataloader/hum_degrade_v3.py .venv/bin/python -m pytest -q
```

訓練預設讀 `~/data/HumTrans_full` 與 `~/.cache/hum_f0_v3/pyin`。可用 `--root`、`--cache` 指定其他位置。校正檔只提供 TRAIN 每人前 5 段延遲的中位數，對齊真人 pYIN 標註。每段先扣除真人音高與譜面差值的中位數。訓練以每 40 ms 取樣的有聲資料，透過 Huber 迭代加權回歸學習 12 個係數。輸入包括離音頭、音尾的時間及相鄰音的音程，輸出受 MIDI pitch bend 限制在 ±2 半音。人聲音色由 SoundFont 提供。

使用 HumTrans 官方 TRAIN 的 13,080 段、3,084,919 個取樣點。VALID 共 765 段，歌曲與 TRAIN 分離。以每段有譜音且 pYIN 信心值大於 0.25 的幀計算音高平均絕對誤差，再給每段相同權重。未使用 TEST。

| 方法 | VALID 平均誤差，音分 ↓ |
|---|---:|
| 原本規則式滑音與抖音 | 58.73 |
| 直接使用譜面音高 | 56.29 |
| 訓練後的銜接曲線 | 55.29 |

以上評估音高曲線。尚未評估主觀自然度、真實樂器錄音品質或 Transformer 補全效果。WAV 三個範例都能產生輸出，但鋼琴伴奏會混入旋律，小提琴的長音會被拆分，小號可能出現殘響誤判。有原譜時優先使用 MIDI。

最後一個測試指令需要本機七組範例輸出。它只讀取指定的參考格點程式，對鋼琴 2 和 4 小節、小提琴及小號各 2 小節、三個 WAV 各 2 小節，比對整個 hum 陣列。這七組皆逐值相同。此檢查只驗證特徵格式與格點化，未載入 v35 模型。
