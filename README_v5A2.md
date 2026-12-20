> **已由 [v5a2readme.md](v5a2readme.md) 取代（含已訓練權重、結果、操作步驟）。以下為舊版，保留備查。**

# V5A2（自由哼唱）使用說明

設計與公式見 `V5A1_完整介紹與V5A2待辦.md` 第 10 節。所有 V5A2 程式都是獨立的 `*_v5a2` 檔，沒有修改 V5A1。

**現況（2026-12-20）**：程式完成並通過自我檢查；V5A1 的 F1 診斷已在驗證集跑完；**V5A2 還沒有正式訓練，沒有結果**。

## 1. 準備

```bash
conda activate env01
cd /home/r14942135/projects/DLMusic115-1_FinalProject_Xpe
T=runs/hum_fit_v3/fit.json
A=runs/v5a1_rel_M_h2_rs0.1_bankA0-full-0.5_s0_aug_thfit     # V5A1，當對照
```

POP909、移調、誤差庫都直接讀 V5A1 的快取。只多一個 HumTrans 細解析度快取，VALID 已建好；TEST 最後才需要：
`python dataloader/hum_data_v5a2.py --build --splits TEST`

## 2. 訓練

```bash
python src/train_v5a2.py --stage F2 --theta $T --aug      # 只改資料
python src/train_v5a2.py --stage F3 --theta $T --aug      # ＋細解析度、時間偏好
python src/train_v5a2.py --stage F4 --theta $T --aug      # ＋音高照抄
python src/train_v5a2.py --stage full --theta $T --aug    # ＋1–8 小節、前後文 dropout（切 n 填 m、demo 用）
```

**GPU 常被占用時，用背景排程**（關掉終端機也會繼續；等空閒顯存 ≥ 8 GB 才開始；依序跑完）：

```bash
bash run_v5a2.sh F2 F3 F4 full                     # 開始
bash run_v5a2.sh F2 F3 F4 -- --max-stretch 1.25    # -- 後面的選項傳給每個訓練
bash run_v5a2.sh status                            # 看進度
bash run_v5a2.sh stop                              # 停止，之後重下同一個指令會接著跑
```

顯存不足時會自動重試（每個 stage 最多 5 次）。紀錄在 `runs/logs_v5a2/`。要求的顯存可改：`NEED_MB=12000 bash run_v5a2.sh F2`。

| stage | 哼唱 | K | 時間偏好 | 音高照抄 | 遮罩小節 |
|---|---|---|---|---|---|
| F0 | 逐格對齊（V5A1 的設定） | 1 | ✗ | ✗ | 2, 4 |
| F2 | 自由變形＋頭尾對齊 | 1 | ✗ | ✗ | 2, 4 |
| F3 | 同上 | 4 | ✓ | ✗ | 2, 4 |
| F4 | 同上 | 4 | ✓ | ✓ | 2, 4 |
| full | 同上 | 4 | ✓ | ✓ | 1–8 |

常用選項：`--seed 1`、`--resume`、`--sigma-max 1`（實驗 3a）、`--eta-max 0.5`（較弱的變形）、`--max-stretch 1.25`（見第 6 節）、
`--init $A`（從 V5A1 權重開始）。完整清單：`--help`。

輸出在 `runs/<名稱>/`：`best.pt`（依驗證集自由哼唱 CE 選）、`curves.png`（每個 epoch 更新）、`history.json`、TensorBoard。

## 3. 評估

```bash
python src/eval_v5a2.py $A --nohum                                        # F1：V5A1 遇到沒對齊的哼唱
python src/eval_v5a2.py $A runs/<F2> runs/<F3> runs/<F4> --conds aligned free:0 free:0.5 free:1 --out runs/eval_v5a2/F2F3F4
python src/eval_v5a2.py runs/<F4> --set humtrans --conds aligned free:0 free:1        # 真人哼唱（VALID）
python src/eval_v5a2.py runs/<full> --mask-bars 4 --conds free:0.5 free:0.5+skip2 free:0.5+skip4   # 切 n 填 m，n = m + skip
```

加 `--limit 64` 可先試跑。輸出 `summary.png`、`diff.png`（模型 − 規則法，附 95% 信賴區間）、`result.json`。
預設只看驗證集；TEST 要加 `--split test --final-test`。

## 4. 推論（命令列）

```bash
python src/infer_v5a2.py runs/<full> --song 050 --bar 20 --cut 4 --hum my_hum.wav            # 切 4 填 4
python src/infer_v5a2.py runs/<full> --song 050 --bar 20 --cut 2 --fill 4 --hum my_hum.wav   # 切 2 填 4
```

不給 `--hum` 會用原旋律模擬自由哼唱。輸出 `result.png`（哼唱、原曲、補全、照抄 attention）、各版本 WAV／MIDI、整首 `full_song.mid`。

## 5. Demo（瀏覽器錄音）

```bash
python src/demo_v5a2.py runs/<full>        # 開 http://localhost:8765
```

在遠端機器跑時，用 VS Code 的「連接埠」轉送 8765。瀏覽器只允許在 localhost 或 https 使用麥克風，不要直接開遠端 IP。

## 6. 使用前要知道的事

1. **變形參數是暫定值。** `WarpParams` 不是從真人量到的，等 F5 錄音後用 `--warp-fit <json>` 取代。在那之前，「自由哼唱」的數字都只代表模擬。
2. **頭尾對齊有時會拉過頭。** 旋律只佔 B 的一小部分時會被硬拉滿；驗證集約 15% 的視窗被拉長超過 1.25 倍。`--max-stretch 1.25` 可排除，預設不排除，以維持和 V5A1 相同的視窗。訓練與評估要用同一個值。
3. **不能量化評估 n < m。** 右側前後文會包含標準答案，所以 `+skip` 只支援 n ≥ m；n < m 只能用推論試聽。
4. 整首 MIDI 由 token 還原：只含 4/4 小節，伴奏八度和音色與原始 MIDI 不同。
5. V5A1 也可以給 `eval`、`infer`、`demo` 使用，方便比較。

## 7. 檔案

| 檔案 | 內容 | 自我檢查 |
|---|---|---|
| `dataloader/hum_warp_v5a2.py` | 自由速度變形、頭尾對齊、錄音 → 小段 | 直接執行 |
| `dataloader/hum_draft_v5a2.py` | 自動對調 k*、規則法、節奏量化 baseline | 直接執行 |
| `dataloader/POPloader_v5a2.py` | POP909 資料集、`pack_hum()`、`splice()` | 直接執行 |
| `dataloader/hum_data_v5a2.py` | 誤差庫、HumTrans 真人評估集 | 直接執行 |
| `Models/hum_chord_transformer_v5a2.py` | 模型；開關全關時與 V5A1 輸出相同 | 直接執行 |
| `src/train_v5a2.py`、`eval_v5a2.py`、`infer_v5a2.py` | 訓練、評估、推論 | |
| `src/demo_v5a2.py`、`demo_v5a2.html` | 網頁 demo | |
| `src/generate_v5a2.py` | 補全、MIDI／WAV、matplotlib 設定（共用） | |
| `hum_degrade`、`humtrans_audio`、`augment`、`style_loss` 的 `_v5a2` | 複製自 V5A1，內容相同 | 直接執行 |
