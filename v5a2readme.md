# Hum2Edit V5A2 操作手冊（給第一次接手的人）

**一句話**：把歌裡的一段旋律切掉（n 小節），哼一段新的旋律（不用跟節拍器，m 小節），模型把它補成跟得上原曲節拍的旋律＋低音＋和聲。
V5A2 是 V5A1 的延伸：V5A1 的哼唱必須逐格對齊答案，V5A2 允許自由速度。設計和公式見 [V5A1_完整介紹與V5A2待辦.md](V5A1_完整介紹與V5A2待辦.md) §10。

> 所有 V5A2 程式都是獨立的 `*_v5a2` 檔，沒有改動 V5A1 或更早的版本。

**你想做什麼？**

| 目標 | 看哪裡 |
|---|---|
| 不裝任何東西，先聽效果 | §1（試聽頁） |
| 自己錄一段哼唱，改一首歌 | §3（Demo）或 §4（命令列） |
| 重新產生試聽頁 | §5 |
| 重新訓練 | §6 |
| 重新評估 | §7 |
| 這個東西到底有多好、哪裡不好 | §8 |

---

## 0. 環境

- Python 環境：conda `env01`（`/home/r14942135/miniconda3/envs/env01/bin/python`）。主要套件：torch、numpy、scipy、mido、matplotlib、librosa（讀錄音）。
- **推論（infer、demo）CPU 就能跑，有 GPU 會自動用。訓練和評估要 GPU**；實測顯存峰值 F2 約 3.6 GB、full 約 5.9 GB。
- GPU 是和別人共用的：開跑前先 `nvidia-smi`；本手冊的背景排程只會停自己啟動的程序。
- 產生試聽頁還需要 `lame`（mp3 編碼，在 `~/miniconda3/envs/DLMusic/bin/lame`）。
- 在專案根目錄下執行所有指令：

```bash
conda activate env01
cd /home/r14942135/projects/DLMusic115-1_FinalProject_Xpe
```

**資料位置**（換機器時用環境變數改，不用改程式）：

| 變數 | 內容 | 預設 |
|---|---|---|
| `POP909_ROOT` | POP909 資料集資料夾 | `/home/r14942135/data/r14942135_private/POP909-Dataset/POP909` |
| `HUMTRANS_ROOT` | HumTrans 真人哼唱（只有評估真人時才需要） | `/home/r14942135/data/r14942135_private/HumTrans` |
| `HUMTRANS_V5A2_CACHE` | HumTrans 細解析度快取 | `~/.cache/humtrans_v5a2`（VALID 已建好） |

## 權重（已訓練好）

都在 `runs/` 下，各有 `best.pt`（約 50 MB）、`curves.png`、`history.json`。名字裡的 `ms1.25` 是訓練時排除被拉伸超過 1.25 倍的視窗（見 §8）。

| 簡稱 | 資料夾 | 用途 |
|---|---|---|
| **F4**（推薦做 2、4 小節的 demo） | `runs/v5a2_F4_rel_M_ms1.25_aug_thfit_s0` | 自由哼唱＋時間偏好＋音高照抄；評估最好 |
| **full**（要切別的長度時用） | `runs/v5a2_full_rel_M_ms1.25_aug_thfit_s0` | 同 F4，但訓練時遮罩 1–8 小節＋前後文 dropout |
| F2、F3 | `runs/v5a2_F2_…`、`runs/v5a2_F3_…` | 消融實驗用 |
| V5A1（對照） | `runs/v5a1_rel_M_h2_rs0.1_bankA0-full-0.5_s0_aug_thfit` | 舊版 |

`runs/v5a2_F2_rel_M_aug_thfit_s0`（沒有 `ms1.25`）是沒跑完的半成品，**不要用**。
後面的指令用 `F4=` 和 `FULL=` 代稱：

```bash
F4=runs/v5a2_F4_rel_M_ms1.25_aug_thfit_s0
FULL=runs/v5a2_full_rel_M_ms1.25_aug_thfit_s0
A=runs/v5a1_rel_M_h2_rs0.1_bankA0-full-0.5_s0_aug_thfit
T=runs/hum_fit_v3/fit.json
```

---

## 1. 聽成品（最快）

私人試聽頁（只有擁有者能開，要分享請擁有者在 claude.ai 上設定）：https://claude.ai/artifact/7j9BHUqvCQ6awi4qEpPA1o
本機檔案：`runs/listen_v5a2/index.html`，用瀏覽器直接開（mp3 都在同一個資料夾，整個資料夾一起搬）。

頁面有 3 首歌 × 4 種切法（切 2 填 2、切 4 填 4、切 4 填 2、切 2 填 4），每組可以比較：原曲、挖空、模擬哼唱、V5A2 補全、不用哼唱、規則法。
**哼唱是電腦模擬的，不是真人**；長度不同的組合沒有標準答案，只能憑耳朵。

## 2. 名詞

| 詞 | 意思 |
|---|---|
| 切 n 填 m | 從歌裡挖掉 n 個小節；哼唱的內容要補成 m 個小節。預設 m = n |
| 自由哼唱 | 速度不固定、不用跟節拍器。模型的輸出會跟著哼唱的旋律走向，但落在原曲的拍子上 |
| 頭尾對齊 | 哼唱前後的靜音剪掉，再把有聲音的部分拉到 16m 格 |
| 自動移調 | 你不一定唱在原曲的調上；程式自己找最合適的移調（結果顯示成「移 ±N 半音」） |
| 規則法 | 對照組：不用模型，直接把哼唱的音高貼上去（也會自動移調） |
| 節奏量化 | 對照組：把哼唱的音用動態規劃吸附到格子上 |
| η / σ | 模擬哼唱的速度變形強度 / 走音強度。η=0 不變形、η=1 變形很大 |

---

## 3. Demo（瀏覽器錄音）

```bash
python src/demo_v5a2.py $F4                 # 開 http://localhost:8765
python src/demo_v5a2.py $FULL --port 8800   # 想用別的 port 或別的模型
```

操作：選歌 → 選從第幾小節切、切幾小節（n）、填幾小節（m） → 錄音（或上傳 wav）→ 按執行 → 聽結果，下方有圖。

- **遠端機器**：用 VS Code 的「連接埠」把 8765 轉送到自己的電腦，再開 `http://localhost:8765`。瀏覽器只在 localhost 或 https 才允許用麥克風，**不要直接開遠端 IP**。
- 結果放在 `runs/demo_v5a2/`，預設只留最近 30 份（`--keep`）。
- 錄音環境盡量安靜；哼完旋律後前後留一點空白沒關係（會自動剪掉）。

## 4. 命令列推論

```bash
# 用自己的錄音，切 4 填 4
python src/infer_v5a2.py $F4 --song 050 --bar 20 --cut 4 --hum my_hum.wav
# 切 2 填 4（長度不同；用 full 比較合理）
python src/infer_v5a2.py $FULL --song 050 --bar 20 --cut 2 --fill 4 --hum my_hum.wav
# 沒有錄音：用原旋律模擬一段哼唱（η=0.5 速度變形，σ=1 走音＋隨機移調）
python src/infer_v5a2.py $F4 --song 050 --bar 20 --cut 4 --eta 0.5 --sigma 1.0
```

常用選項：

| 選項 | 說明 |
|---|---|
| `--song` / `--bar` | POP909 歌曲編號；從全曲第幾個 4/4 小節開始切（0 起算） |
| `--cut n` / `--fill m` | 切幾小節 / 填幾小節（預設 m = n）；`--cut 0` = 純插入 |
| `--hum-start` / `--hum-end` | 只用錄音的某一段（秒） |
| `--chord keep\|off\|"C:maj G:maj …"` | 重複原和弦 / 不給和弦 / 自己指定（每小節一個） |
| `--temperature` | 預設 0.8；越低越保守 |
| `--rounds` | MaskGIT 輪數，預設 10 |
| `--seed` | 每個 seed 會得到不同結果 |
| `--out` | 輸出資料夾 |

輸出：`result.png`（哼唱、原曲、補全、attention 圖）、`original / cut / fill / nohum / rule` 各一份 `.wav` 和 `.mid`、整首 `full_song.mid`、`info.json`。
`rule` 是規則法；它沒有伴奏，所以伴奏借用 `nohum` 的，只供比較旋律。

## 5. 重新產生試聽頁

```bash
python src/make_listen_v5a2.py $F4                              # 3 首歌，輸出 runs/listen_v5a2/
python src/make_listen_v5a2.py $F4 --songs 4 --seed 1 --eta 0.5 --sigma 1.0 --out runs/listen_seed1
```

案例是用 `--seed` 固定抽的，不挑結果。需要 `lame`。產生後整個資料夾（`index.html` 和各案例的 mp3）就是一個靜態網站。

## 6. 訓練

```bash
python src/train_v5a2.py --stage F4 --theta $T --aug --max-stretch 1.25
```

| stage | 哼唱 | K（每格幾個子格） | 時間偏好 | 音高照抄 | 遮罩小節 |
|---|---|---|---|---|---|
| F0 | 逐格對齊（= V5A1） | 1 | ✗ | ✗ | 2, 4 |
| F2 | 自由變形＋頭尾對齊 | 1 | ✗ | ✗ | 2, 4 |
| F3 | 同上 | 4 | ✓ | ✗ | 2, 4 |
| F4 | 同上 | 4 | ✓ | ✓ | 2, 4 |
| full | 同上 | 4 | ✓ | ✓ | 1–8 |

**GPU 常被占用時用背景排程**（關終端機也會繼續，等空閒顯存 ≥ 8 GB 才開始，依序跑完，OOM 自動重試）：

```bash
bash run_v5a2.sh F2 F3 F4 full -- --max-stretch 1.25    # -- 後面的選項傳給每個訓練
bash run_v5a2.sh status                                 # 看進度
bash run_v5a2.sh stop                                   # 停止；重下同一個指令會接著跑
NEED_MB=12000 bash run_v5a2.sh F4                       # 提高需要的空閒顯存
```

紀錄在 `runs/logs_v5a2/`。`--theta` 和 `--aug` 要和 V5A1 一致（訓練時用的哼唱誤差模型和資料增強）。

其他選項：`--seed 1`、`--resume`、`--init $A`（從 V5A1 權重開始）、`--sigma-max 1`、`--eta-max 0.5`、`--warp-fit <json>`（用真人量到的變形參數取代暫定值）。完整清單 `--help`。
輸出在 `runs/<名稱>/`：`best.pt`（依驗證集自由哼唱 CE 選）、`last.pt`、`curves.png`、`history.json`、TensorBoard。
**`--max-stretch` 訓練和評估必須一致。**

## 7. 評估

```bash
python src/eval_v5a2.py $A $F4 --names V5A1 F4 --conds aligned free:0 free:0.5 free:1 --max-stretch 1.25 --out runs/eval_v5a2/my_eval
python src/eval_v5a2.py $F4 --set humtrans --conds aligned free:0 free:1               # 真人哼唱（VALID）
python src/eval_v5a2.py $FULL --mask-bars 4 --conds free:0.5 free:0.5+skip2 free:0.5+skip4   # 切 n 填 m，n = m + skip
```

- `--limit 64` 先試跑。輸出 `result.json`、`summary.png`、`diff.png`（模型 − 規則法，附 95% 信賴區間）。
- 條件寫法：`aligned`（逐格對齊）、`free:η`（自由速度變形強度 η）、`+skipS`（多切 S 小節）。
- 規則法、節奏量化會自動加進比較。
- 預設只看**驗證集**。TEST 要 `--split test --final-test`，而且 TEST 已經被看過很多次，只在最後報告時用一次。調參和選模型只能看驗證集。
- 指標：`pitch`（音高正確率）、`rel`（相對音程）、`onF`（起音 F1，同一格）、`onF1`（±1 格）、`contour`（輪廓距離，越低越好）、`jump`、`chord`。

## 8. 結果與限制（驗證集 1107 視窗、86 首；請照實引用）

每格是 `音高正確率 ／ 起音 F1`（遮罩 2、4 小節，用真實誤差庫模擬走音）：

| 哼唱條件 | 規則法 | 節奏量化 | V5A1 | **F4** | full |
|---|---|---|---|---|---|
| 逐格對齊 | .586／.815 | .584／.816 | .515／.918 | .484／.846 | .464／.841 |
| 自由、無變形 | .508／.620 | .527／.741 | .437／.803 | .477／.835 | .457／.826 |
| 自由、中等變形 | .414／.495 | .431／.651 | .365／.719 | .451／.821 | .434／.814 |
| 自由、強變形 | .357／.445 | .375／.598 | .331／.682 | .431／.804 | .414／.799 |

**能說的**
- 哼唱越不對齊，V5A2 比 V5A1 和規則法好得越多；起音 F1 在所有條件下都比規則法高 0.21–0.36。
- 對音高貢獻最大的是「音高照抄」（F4 比 F3 好）；時間偏好和細解析度單獨看沒有增益（F3 ≈ F2）。

**不能說的 / 要小心**
1. **哼唱對齊時，規則法的音高比 V5A2 準**（.586 vs .484）。V5A2 的優勢只在哼唱不對齊時。
2. **輪廓距離比規則法和節奏量化差**（模型 .59–.64，對照 .46）：模型沒有逐音跟著哼唱走，「輸出像跟著哼唱」只部分達成。
3. F4 的音高在「自由、無變形」比節奏量化低（.477 vs .527）；對節奏量化的信賴區間尚未算。
4. **所有「自由哼唱」數字都是模擬**。變形參數（`WarpParams`）是暫定值，不是從真人量的；真人自由哼唱錄音還沒有收（待辦 F5）。
5. **n ≠ m 沒有標準答案**。n < m 會讓右側前後文洩漏答案，所以量化評估只支援 n ≥ m。n > m 的結果（自由、中等變形）：F4 的音高 skip2 為 −.026 [−.049, −.001]、skip4 為 −.005 [−.023, +.015]（對規則法），起音仍高約 .29。兩者都只在驗證集、單一 seed。
6. **`--max-stretch 1.25`**：旋律只佔切口一小部分時，頭尾對齊會把它硬拉滿；驗證集約 15% 的視窗被拉超過 1.25 倍。目前所有結果都已排除這些視窗，換句話說對「很短的哼唱配很長的空缺」沒有報告。
7. 只有單一 seed；沒有跑 TEST。
8. 聲音是簡單合成器；整首 MIDI 由 token 還原，只含 4/4 小節，伴奏音色和八度與原 MIDI 不同。

## 9. 常見問題

| 狀況 | 處理 |
|---|---|
| `CUDA out of memory` 或訓練沒開始 | 別人占著 GPU：`nvidia-smi` 看；用 `run_v5a2.sh` 排隊；推論可用 CPU（慢一點） |
| 瀏覽器不讓錄音 | 一定要 `localhost` 或 https；遠端機器要轉送連接埠 |
| 找不到歌曲資料夾 | 設 `POP909_ROOT` 或加 `--data-root` |
| 「有看不懂的和弦」 | `--chord` 的格式是 `C:maj G:maj A:min …`，每小節一個，數量要等於填入的小節數 |
| 結果提示「哼唱自動移調 ±N 半音」 | 正常：你的音域和原曲不同，程式已經對調 |
| 哼唱太短或沒有聲音 | 會顯示警告；請重錄，至少要有幾個明確的音 |
| 用到 V5A1 的權重 | `infer`、`eval`、`demo` 也能載入 V5A1 權重（V5A2 開關全關，輸出與 V5A1 相同） |
| 腳本內嘗試 `import` 失敗 | 一定要在專案根目錄、用 `env01` 的 python 執行 |

## 10. 檔案一覽

| 檔案 | 內容 | 自我檢查 |
|---|---|---|
| `dataloader/hum_warp_v5a2.py` | 自由速度變形、頭尾對齊、錄音 → 小段 | 直接執行該檔 |
| `dataloader/hum_draft_v5a2.py` | 自動移調、規則法、節奏量化 | 直接執行該檔 |
| `dataloader/POPloader_v5a2.py` | POP909 資料集、`pack_hum()`、`splice()` | 直接執行該檔 |
| `dataloader/hum_data_v5a2.py` | 誤差庫、HumTrans 真人評估集 | 直接執行該檔 |
| `Models/hum_chord_transformer_v5a2.py` | 模型（開關：`hum_k`、`time_bias`、`copy`） | 直接執行該檔 |
| `src/train_v5a2.py` / `eval_v5a2.py` / `infer_v5a2.py` | 訓練 / 評估 / 推論 | `--help` |
| `src/demo_v5a2.py` + `demo_v5a2.html` | 網頁 demo | |
| `src/make_listen_v5a2.py` | 靜態試聽頁 | |
| `src/generate_v5a2.py` | 補全、MIDI／WAV、matplotlib 設定（共用） | |
| `run_v5a2.sh` | 背景排隊訓練 | `status` |

每個模組直接執行會跑自我檢查，改動後可以先跑一下。舊的簡短說明在 [README_v5A2.md](README_v5A2.md)（已過時，沒有結果）。
