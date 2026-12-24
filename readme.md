# Hum-to-Inpaint · Clean+C 試聽

用哼唱和和弦補回 POP909 樂曲的缺口。專案內附三組 Clean+C 最佳權重，共約 130 MB，可直接推論。模型架構見 [v3.5](README_v35.md)。

## 產生試聽頁面

在專案根目錄執行。請把 POP909_ROOT 指向內含 001、002 等歌曲資料夾的目錄。資料集需自行準備。

```bash
python -m pip install torch numpy scipy mido librosa
export POP909_ROOT="$HOME/data/POP909-Dataset/POP909"
python src/demo_v3.py --n 1
```

用瀏覽器開啟 `runs/demo_v3/index.html` 比較原曲、挖空和各種補全結果。沒有 HumTrans 時會略過資料集錄音，仍可使用自己的 WAV。要加入 HumTrans 範例，請在執行前設定 `HUMTRANS_ROOT` 指向含 `train_valid_test_keys.json` 的目錄。

```bash
# 跟著每分鐘 90 拍錄音，從缺口第一拍開始哼唱
python src/demo_v3.py --n 1 --hum-wav my.wav --bpm 90
# 加入人聲試聽，需先安裝 TiMidity++ 和 FluidR3 GM SoundFont
python src/demo_v3.py --n 1 --vocal soprano
# 指定另一組權重
python src/demo_v3.py checkpoints/clean_c_s1 --n 1
```

- `demo_v3.py` 和 `generate_v3.py` 預設讀取 `checkpoints/clean_c_s0/best.pt`。三組權重來自 seed 0、1、2 的最佳驗證模型，保留原始參數精度，已移除訓練機的資料集絕對路徑。
- Demo 會用預設走音參數產生對照範例，因為 Clean+C 訓練時關閉了擬哼唱的走音。真人錄音預設做半音吸附，可用 `--no-snap` 關閉。
- `checkpoints/humtrans_calib.json` 內含 HumTrans TRAIN 每人前五段的延遲。個人錄音可依 [校正說明](dataloader/hum_calib.py) 設定 `--hum-user`，未校正時使用 0.18 秒。
- [score2vocal](score2vocal/README.md) 只在指定 `--vocal` 時載入。預設用 SoundFont，選用 SoulX-Singer 時需另外安裝模型。

## 比較音高吸附前後的表現

準備好 POP909 與 HumTrans TEST 後，用三組權重評估。可加 `--limit 10` 快速檢查流程。完整評估建議使用 GPU。

```bash
export HUMTRANS_ROOT="$HOME/data/HumTrans"
python experiments/clean_c_snap/evaluate.py --models checkpoints \
  --conds clean_c clean_c+snap --diffs clean_c+snap:clean_c \
  --out runs/clean_c_snap/check.json
```

[原始實驗結果](experiments/clean_c_snap/RESULTS.md) 使用 MIDI 標註對齊。Demo 預設使用個人延遲校正，兩者的對齊條件不同。
