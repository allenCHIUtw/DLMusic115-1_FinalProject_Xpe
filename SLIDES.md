---
marp: true
paginate: true
title: Team15 進度簡報：和弦條件旋律補全（Hum-to-Inpaint 原型）
---

# 和弦條件旋律補全
### Hum-to-Inpaint 的第一個原型：進度簡報

Team15 · DL Music 期末專題

> 本檔為 [Marp](https://marp.app/) 格式，在 GitHub 上可直接閱讀；
> 用 `npx @marp-team/marp-cli SLIDES.md --pptx` 可轉成投影片。

---

## 1. 我們想做什麼

- 最終目標：**歌聲接龍**：在一首歌的中間，用唱或哼的方式補上一段音樂
- 目前有兩種解讀，**尚未決定**：
  - **(a)** 歌聲是前後文，模型補出中間的旋律
  - **(b)** 歌聲是中間那段，模型把它接進歌裡（調性、速度對齊，加上伴奏）
- 這份原型先處理兩者共同的核心問題：
  **給定前後文和和弦，模型能不能補出合理的中間旋律？**

---

## 2. 目前原型的設定

- 資料：**POP909**（909 首華語流行歌，含旋律、和弦、調性、拍點標註）
- 任務：16 小節的旋律中，遮住中間 **2 或 4 小節**，讓模型補回來
- 比較三種條件：

| 條件 | 模型看到的和弦資訊 |
|---|---|
| Ⓐ none | 不給和弦 |
| Ⓑ abs | 絕對和弦：(根音, 和弦性質) |
| Ⓒ rel | 相對和弦：((根音 − 主音) mod 12, 和弦性質, 大/小調) |

- 研究問題：和弦條件有沒有幫助？相對表示是否對**沒看過的調**更穩健？

---

## 3. 資料處理（`dataloader/POPloader.py`）

- 只取 4/4 拍；排除 29 首三拍子歌 → **880 首可用**（69,949 小節）
- 以 16 分音符為一格：音高 0–127、`HOLD`、`REST`、`MASK`
- 同一格有多個音時取最高音（skyline），音符起點幾乎都對齊格點（殘差中位數 0.002 拍）
- 和弦：每小節取重疊最長的和弦，16 種性質，忽略轉位
- 依**歌曲**切分 8:1:1：train 704 / val 88 / test 88 首
  （9,097 / 1,109 / 1,214 個視窗）
- 遮罩：訓練時每次隨機；驗證與測試固定 seed，確保可重現

---

## 4. 資料的合理性檢查

| 檢查項目 | 結果 |
|---|---|
| 旋律音落在調內的比例 | 99.4%（隨機約 58%） |
| 旋律音是和弦內音的比例 | 58.2%（和弦錯開 3 小節：44.3%） |
| 切分是否重疊 | 無重疊 |
| abs 編碼移調後是否不變 | 否（符合預期） |
| rel 編碼移調後是否不變 | 是 |

→ 和弦對旋律確實有資訊量，條件化**有機會**有效果，但仍需實驗確認。

---

## 5. 模型（`Models/simple_transformer.py`）

- 雙向 Transformer encoder，8 層、dim 384、6 heads，約 **14.3M 參數**
- 和弦 embedding **只加在被遮住的小節**：

$$h_t = E(x_t) + PE(t) + \sum_{k \in M} \mathbb{1}[t \in \text{bar } k]\, W_c\, e(\phi(c_k))$$

- Loss：只在遮罩位置算 cross-entropy
- 訓練（`src/train.py`）：AdamW、warmup + cosine、bf16、early stopping

![w:900](chord_infilling_arch.png)

---

## 6. 下一版架構構想（尚未實作）

![w:1000](chord_infilling_arch_v2.png)

- 凍結 Ⓐ 當基底，每層加和弦 cross-attention adapter（零初始化）
- 新增 Ⓓ：**打亂和弦**的對照組，用來區分「和弦內容」和「多了參數」的效果
- Ⓐ 本身就是無條件模型，可直接做 classifier-free guidance

---

## 7. 目前結果

| 模型 | val NLL（遮罩位置，越低越好） |
|---|---|
| Unigram baseline | 約 2.09 |
| **Ⓐ none** | **1.093**（第 39 epoch，第 47 epoch early stop） |
| Ⓑ abs / Ⓒ rel | **尚未訓練** |

- 已能輸出 MIDI / WAV（`src/generate.py`），並產生試聽網頁
- 解碼方式影響很大（48 個 val 視窗）：

| | 孤立 HOLD 比例 | 平均音程跳躍 |
|---|---|---|
| 原曲 | 0 | 2.23 |
| 一次獨立取樣 T=1 | 0.059 | 3.35 |
| 由左到右取樣 T=0.8 | 0.038 | 2.77 |

---

## 8. 預計檢驗的假設（`src/validate.py`）

- **H1**：給和弦能降低 NLL（ΔNLL > 0）
- **H2**：在訓練時沒看過的調上，Ⓒ 退化得比 Ⓑ 少
- **H3**：遮罩前後**調性不同**時（跨調接縫），和弦條件的效果
- 信賴區間：以「歌曲」為單位 bootstrap 95%
- 指標：NLL、音高 NLL、接縫 NLL、和弦內音命中率、接縫音程跳躍

⚠️ H3 樣本太少（val 61 個視窗 / 9 首歌），目前**不足以下結論**

---

## 9. 相關研究：最接近的幾篇

| 研究 | 和我們的關係 |
|---|---|
| Tan, Su & Yang, ISMIR 2022 | 也在 POP909 做旋律補全，條件是**結構**而非和弦 |
| Polyffusion（Min et al., ISMIR 2023） | 和弦 cross-attention + CFG，同樣用 POP909 |
| Coco-Mulla（Lin et al., 2023） | 凍結 MusicGen + 和弦 adapter（音訊領域） |
| HumTrans（Liu et al., 2023） | 哼唱 ↔ 旋律 MIDI 配對資料，可作為之後的測試集 |

- 「和弦條件的旋律補全」**已有相近研究**，貢獻不能只靠「組合現有方法」
- 可能的定位：**新評估**（跨調、沒看過的調）與**新發現**（相對表示是否真的較穩健）

---

## 10. 已知問題（依嚴重程度）

1. **方向未定**：(a) 或 (b) 會決定遮罩任務與評估方式
   → 先做兩者共用的資料層，只有任務層等決定
2. **Ⓒ 看不到主音，但輸出是絕對音高**：模型得自己猜調
   → 加入相對音高 token 作為選項
3. **POP909 沒有歌聲**：訓練與實際使用情境有落差
   → 用模擬哼唱誤差做增強，以 HumTrans 真實哼唱測試
4. **H3 樣本少**：結論的統計力不足
   → 改用移調資料增加跨調樣本，或只當作探索性分析

---

## 11. 下一步：重新整理 dataloader

```
dataloader/
  schema.py      統一格式 Song：音符、拍點、和弦、調性（以「拍」為單位）
  sources/
    pop909.py    POP909 → Song
    humtrans.py  HumTrans → Song（之後）
  tokenize.py    Song → 16 分格 token（絕對或相對音高）
  augment.py     移調、模擬哼唱誤差
  tasks.py       遮罩方式：(a) 補中間 / (b) 接入歌聲
  loader.py      切分、快取、DataLoader
```

- 驗收標準：拆完後 POP909 產生的 token 與現版**完全相同**
- 之後：訓練 Ⓑ / Ⓒ / Ⓓ，跑 H1–H3

---

## 12. 想和大家討論的問題

- 我們的「歌聲接龍」比較接近 (a) 還是 (b)？使用者實際會怎麼用？
- 如果和弦條件在 H1 沒有顯著幫助，我們還能從這個結果學到什麼？
- 跑實驗前，我們能不能先預測 Ⓑ 和 Ⓒ 誰比較好？理由是什麼？
- HumTrans 沒有和弦標註，測試時和弦要從哪裡來？
- 一個月內，哪一個假設最值得優先驗證？

---

## 附錄：如何重現

```bash
conda activate env01
python dataloader/POPloader.py                 # 建立快取並印出統計
python src/train.py --cond none                # 也可用 abs / rel
python src/validate.py runs/none_s0/best.pt runs/abs_s0/best.pt runs/rel_s0/best.pt
python src/generate.py runs/none_s0/best.pt --n 3   # 輸出 MIDI / WAV 試聽頁
```

- POP909：Wang et al., ISMIR 2020（[GitHub](https://github.com/music-x-lab/POP909-Dataset)）
- 資料與訓練輸出（`runs/`、`*.pt`、`*.wav`、`*.mid`）不放進 repo
