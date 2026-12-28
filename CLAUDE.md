# GPU 使用指南（給所有在這個專案工作的 agent）

這台主機只有一張 RTX 5090（32 GB），由多人共用，**強制排程**。完整規範：`/data/gpu-board/README.md`（`/data/personal/gpu-board/README.md` 為同一份說明）。

## 核心規則：任何會用到 CUDA 的程式，都要走 `gpu`

核心層鎖定了 `/dev/nvidia-uvm`。**未經排程直接 `python xxx.py` 會拿不到 GPU**。這個專案已經發生過一次：2026-12-25 的 V5A4 訓練是用 `run_v5a4.sh` 直接啟動的，日誌出現 `CUDA initialization: CUDA unknown error`，程式**無聲退回 CPU**（日誌寫 `on cpu`），一個 epoch 跑了約 1 小時，最後被 `Killed`（137）。

所以：
- **不要**直接執行 `src/train_v5a4.py`、`generate_v5a4.py`、`infer_v5a4.py`、`eval_*.py`、`diag_v5a4.py`、`tune_v5a4.py`、`demo_*.py` 等會用 GPU 的腳本。
- **不要**再用 `bash run_v5a4.sh ...`（見下方「已淘汰」）。
- 不碰 CUDA 的工作（讀檔、前處理、畫圖、`--help`、import 檢查、純 CPU 計算）可以直接跑。

## 指令

| 目的 | 指令 |
|---|---|
| 看狀態與排隊 | `gpu status`（或 `/data/gpu-board/board.md`） |
| 背景訓練 | `gpu run --name <名稱> --max-hours <時數> -- python ...` |
| 互動 debug／短推論 | `gpu interactive --name <名稱> --hours 2`，進去後直接 `python ...`，`exit` 即釋放 |
| 取消工作 | `gpu cancel <job_id>` |
| 看紀錄 | `tail -f ~/lab-gpu-logs/<job_id>_<name>.log` |
| 近 7 天用量 | `gpu report` |

`gpu run` 會保留目前的 conda 環境與目前目錄，所以**先 `cd` 到本專案根目錄、啟用 `env01`，再送出**：

```bash
cd ~/projects/DLMusic115-1_FinalProject_Xpe
conda activate env01
```

## 限制

- 訓練單次 ≤ **48 小時**，互動 ≤ **2 小時**。超時會被自動停止。
- 每人同時 **1 個執行中 + 3 個排隊中**，帳號輪轉。一次不要送超過 4 個，分批送。
- 單任務 ≤ **12 CPU / 22 GB RAM**。DataLoader 的 `num_workers` 不要超過 CPU 上限。
- 不要讓 Jupyter／Python 閒置佔著 VRAM 過夜（超過 1 GB 且 0% 使用率滿 2 小時會被標記）。
- 超過 48 小時的訓練必須能 resume，分段接力。

## 這個專案的 V5A4 訓練怎麼送

`src/train_v5a4.py` 支援 `--resume`（從最後完成的 epoch 接續，已跑完的不會重跑），預設 `--epochs 80`。參數取自舊的 `run_v5a4.sh`：

```bash
cd ~/projects/DLMusic115-1_FinalProject_Xpe
conda activate env01
gpu run --name v5a4_v5a2_cross025 --max-hours 24 -- \
  python -u src/train_v5a4.py --arch v5a2 --theta runs/hum_fit_v3/fit.json \
  --aug --resume --cross-p 0.25
```

- 每個工作一個 `gpu run`，**不要自己寫會輪詢、會自己啟動訓練的腳本**。
- 工作清單在 `runs/queue_v5a4.txt`（目前只有 `v5a2 --cross-p 0.25` 是啟用的，其他是註解）。一個跑完、確認結果，再送下一個。
- 訓練輸出在 `runs/<run 名稱>/`（`best.pt`、`last.pt`、`history.json`、`metrics.csv`），`--resume` 會讀這裡。**不要刪除這個目錄。**

## 送出前、送出後的檢查

1. `echo "[$CUDA_VISIBLE_DEVICES]"`：必須是空白（未設定）。如果在 shell 設成空字串，GPU 會被遮掉。若有設定，先 `unset CUDA_VISIBLE_DEVICES`。
2. 確認 `HF_HOME` 和 `TORCH_HOME` 指向 `/data/personal/r14942135/.cache/...`（`echo $HF_HOME $TORCH_HOME`）。
3. `gpu status` 看自己的名額（1 跑 + 3 排）。
4. 工作開始後，**看日誌第一段**：應該顯示 `on cuda`（舊日誌的格式是 `on cpu`），如果是 `on cpu` 或出現 `CUDA initialization` 警告，代表沒拿到 GPU，立刻 `gpu cancel`，不要讓它用 CPU 跑下去。

## 已淘汰：`run_v5a4.sh`

`run_v5a4.sh` 是舊的排隊腳本（自己輪詢顯存、自己啟動 `train_v5a4.py`）。它**繞過 `gpu` 排程**，在強制排程下拿不到 GPU，不要再用。`status` 和 `stop` 子命令只用來查看或停止舊的程序。

## 儲存空間

系統碟 `/` 寫滿會讓整台機器的所有人訓練一起掛掉。

- 資料集、checkpoint、模型輸出、conda 環境、各種快取，放 `/data/personal/r14942135/`。`/home` 只放程式碼和小檔。
- 已搬到 `/data/personal`：`~/.cache/huggingface`、`~/.cache/torch`（以環境變數導向）、`~/miniconda3/envs`（`~/miniconda3/envs` 是指向 `/data/personal/r14942135/miniconda3_envs` 的 symlink，**不要刪除或改動這個 symlink**）。
- 新的大型輸出（checkpoint、`runs/` 大檔、音訊資料）請寫到 `/data/personal/r14942135/<專案>/`，專案內用 symlink 指過去。
- 環境變數（`~/.bashrc`）：
  ```bash
  export HF_HOME=/data/personal/$USER/.cache/huggingface
  export TORCH_HOME=/data/personal/$USER/.cache/torch
  ```
  非互動式 shell 可能讀不到這兩個變數，在腳本裡需要時請明確 export。

## 給 agent 的行為準則

- 要啟動訓練或 GPU 推論前，先告訴使用者：工作名稱、`--max-hours`、預計用的資源，再送出。
- 送出前先 `gpu status`，確認使用者的 1 跑 + 3 排名額還有空位。
- 不要終止、取消或搬動別人的程序或檔案。看到別人未排程占卡，只提醒使用者。
- 不要刪除使用者的資料、`runs/`、環境或備份（如 `~/miniconda3/envs.bak`），除非使用者明確要求。
- 不確定某個動作會不會用到 GPU 時，先問使用者。
