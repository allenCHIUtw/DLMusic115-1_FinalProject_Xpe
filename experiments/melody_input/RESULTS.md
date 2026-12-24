# Task 1　HumTrans 哼唱音高擷取

以 CPU 執行 Demo 時，建議選 SwiftF0 0.3.0。保留 pYIN 作為預設與實驗基準，兩者使用相同的個人延遲和 Transformer 輸入格式。

```mermaid
flowchart TD
    A[真人哼唱 16 kHz 單聲道] --> B[擷取 F0 與信心值]
    A --> C[librosa 偵測起音]
    B --> D[依方法的門檻判斷有聲幀]
    E[TRAIN 每人 5 段校正延遲的中位數] --> F[quantize_window 對齊至十六分音符]
    G[MIDI 提供速度與小節起點] --> F
    C --> F
    D --> F
    F --> H[遮罩內寫入相對音高、有聲、起音]
    H --> I[固定 A+C Transformer 預測缺口旋律]
    J[缺口外的旋律] --> I
    I --> K[計算遮罩內的旋律 NLL]
    L[配對 MIDI 缺口旋律] --> K
    L --> M[計算逐格音高命中率與 F1]
    F --> M
```

## 驗證結果

HumTrans VALID 共 25 首，每首隨機抽兩位不同歌手各一段，合計 50 段、約 310 秒。取前最多 8 小節的中央 2 小節作為缺口，前後各保留約 0.4 秒錄音供估音。固定使用 `a_c_s0`，關閉和弦條件與半音吸附。單執行緒 CPU 預熱後計時，僅含擷取音高及解碼，排除讀檔、共用起音偵測、模型載入與 Transformer。

| 方法 | 模型檔 MB | 門檻 | 毫秒／秒音訊 ↓ | 音高命中 ↑ | 有聲 F1 ↑ | 起音 F1 ↑ | 旋律 NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SwiftF0 | 0.135 | 0.50 | 9.3 | 58.12% | 93.08% | 67.55% | 0.9737 |
| Basic Pitch | 0.230 | 0.30 | 25.5 | 50.34% | 87.76% | 65.56% | 0.9901 |
| RMVPE | 185.846 | 0.03 | 82.8 | 56.91% | 95.93% | 65.61% | 1.0238 |
| pYIN | 無權重 | 0.25 | 256.3 | 57.11% | 90.44% | 66.56% | 0.9679 |
| CREPE Tiny | 1.962 | 0.25 | 264.5 | 56.31% | 96.37% | 65.36% | 1.0619 |

音高命中率以 MIDI 有音的格數為分母。計分時，將每段共同有聲格的音高差中位數四捨五入至整數半音，扣除此移調後，誤差在 ±50 cents 內算命中。漏唱或漏檢計為未命中。移調值只用於評分。配對 MIDI 與實際哼唱可能有差異，因此這項指標也受唱準程度與節奏偏移影響。有聲和起音 F1 均要求落在同一格。

NLL 是模型對正確旋律 token 的平均負對數機率。以歌曲為單位配對重抽樣 10,000 次，SwiftF0 減 pYIN 的 NLL 差為 +0.0058，95% 區間為 [−0.0285, +0.0383]。樣本不足以確定兩者補全品質的排名。SwiftF0 的優勢是擷取速度約為 pYIN 的 27.5 倍。

## 重跑方式

在含有 `dataloader/hum_calib.py` 的本機版本從 `v35_merge` 執行。需備妥 HumTrans、`runs/align_calib/calib.json` 和 A+C 權重。乾淨主幹缺少校正模組時，單段推論可使用 `run.py --delay` 傳入已知校正秒數。

- [SwiftF0](https://pypi.org/project/swift-f0/0.3.0/) 使用 `swift-f0==0.3.0`，支援單音輸入。
- [Basic Pitch](https://github.com/spotify/basic-pitch) 使用 ICASSP 2022 的 `nmp.onnx`，以 `BASIC_PITCH_ONNX` 指定位置。此處逐幀取最強 contour，未評測完整複音轉譜。
- [RMVPE](https://huggingface.co/Scicom-intl/rmvpe-onnx) 用 `RMVPE_ONNX` 指定接受原始音訊的 ONNX 版本。兩個 ONNX 檔也可分別存成 `runs/melody_input/nmp.onnx` 和 `runs/melody_input/rmvpe.onnx`。
- [torchcrepe](https://github.com/maxrmorrison/torchcrepe) 使用 Tiny，峰值附近加權解碼。CREPE Full 未納入這輪比較。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/melody_input/benchmark_f0.py
python experiments/melody_input/compare_f0.py runs/melody_input/f0_valid.json
```
