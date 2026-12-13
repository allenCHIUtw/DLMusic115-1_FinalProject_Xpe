---
title: DL_music Team15 共編

---

# Project summary
---
title: ""
tags: ""
---

|f |f |
|---|---|
# Document & Essay survey

## HumTrans: A Novel Open-Source Dataset for Humming Melody Transcription and Beyond

* ICASSP 2024

### Contribution
建立大規模的真實人類哼唱音訊與 MIDI 配對資料集
* 由 10 位有相關專業的大學生哼唱，以「Da-Da-Da」發聲
* 共 14614 筆資料，來自 500 首歌曲
* 總時數 56.22 小時
* MIDI 的部分只有旋律沒有和弦和伴奏

### Evaluation Metrics
1. 使用 mir_eval toolkit，根據正確配對的音符，計算 Precision, Recall 以及 F1-score
2. Octave-Invariant Evaluation: 嘗試將整段參考旋律升高或降低數個八度，再選取 F1 最高的結果

## Dynamic HumTrans: Humming Transcription Using CNNs and Dynamic Programming

### Contribution
1. 修正 HumTrans 的 label
    * 原始的 HumTrans 資料集有 Onset 和 Offset 沒有對齊的問題
    * 處理完後保留大概七千多筆資料
2. 使用 CNN 與動態規劃來完成 MIDI 轉錄的任務，模型架構:
    1. Audio
    2. CQT
    3. Harmonic Stacking
    4. (Conv2D + Batch Norm + ReLU) * n
    5. Dynamic Programming

### Methodology
1. CQT、Harmonic Stacking
    與一般的 Spectrogram 不同，CQT 後頻率會以對數分布，Harmonic Stacking 透過對 CQT 頻率軸進行位移，將對應的諧波資訊排列到不同 channels 的相同音高位置上，將原本分散在頻率軸上的諧波對齊，
2. 假設有 T 個 audio frame 以及 L 個可能的音符類別數量，CNN 輸出的大小為 $L\times T$
3. 直接選擇每個 frame 機率最高的音符的話，生成的結果可能會太 noisy，因此使用動態規劃來選出一條分數最高的路徑，並規定
    * 起點和終點必須是 dummy note
    * 如果上一個 frame 不是 dummy note，則這個 frame 只能是同一個音符或是 dummy note (即每顆音符的開頭和結尾都必須是 dummy note)

## Melody Infilling with User-Provided Structural Context

* ISMIR 2022
* Yi-Hsuan Yang

### Contribution
使用 Encoder-Decoder based Transformer 來完成 music infilling 的任務
* 給定 Past context 和 future context (各 6 小節)，生成中間片段的旋律
* Structural-aware infilling: 希望模型在生成的時候考慮到整首歌的 structure (i.e. ABA'B') (假設已由使用者給定)

### Methodology
* 使用 POP909 dataset

1. 使用 REMI-based token representation，包含 Bar tokens 來標註剩餘的生成節數，以及 Struct, Tempo, Position, Pitch 和 Duration tokens
2. 為了 apply Transformer 的 causal masking，decoder 輸出入的 sequence 從 $\{C_\text{past}, T, C_\text{future}\}$ reorder 成 $\{C_\text{past}, C_\text{future}, T\}$，並且為了讓模型正確理解 segment 之間的順序，作者在 positional embedding 之上引入 "order embedding"，在屬於同一個 segment 的 token 的 positional embedding 上加上一個相同的 order embedding 向量
![螢幕擷取畫面 2026-12-10 180741](https://hackmd.io/_uploads/HkEZcxdgmg.png =60%x)
3. 使用者在生成時可以給定多個 structural context $G$ 來當作 condition，生成時會有個 selector 選擇其中一個 $G_k$ 來當作 encoder 的 input (或不選，只使用 decoder)

### Evaluation Metrics
1. Pitch class histogram cross entropy (H)
compute per test case the pitch class histogram of $T$, and that histogram of the concatenation of $C_\text{past}$ and $C_\text{future}$, and then report the cross entropy between these two histograms
2. Grooving pattern similarity (GS)
use per bar a 16-dim binary vector indicating where there is at least a note onset for every position in a bar, calculate one minus the normalized XOR difference between every pair of bars, one from $T$ and the other from either $C_\text{past}$ and $C_\text{future}$, and then report the average per test case
3. Melody distance (D)
proposed by Hu et al.

## Polyffusion: A Diffusion Model for Polyphonic Score Generation with Internal and External Controls
- ISMIR 2023
- Lejun Min, Junyan Jiang, Gus Xia, Jingwei Zhao

![watermarked_img_393087608633494264](https://hackmd.io/_uploads/H1liUeFl7e.webp)

### Contribution
1. 提出首個針對多軌/複音符號音樂（Polyphonic Symbolic Music）的擴散生成模型，將 Piano Roll 視為多通道二維圖像進行去噪生成
2. 統一「內部控制（Internal Control）」與「外部控制（External Control）」於單一擴散框架中：
   - **Internal Control**：透過空間遮罩（Inpainting Mask）固定任意時間片段或特定音高範圍（例如給定前後文、給定主旋律生成伴奏、或局部小節重寫）
   - **External Control**：透過 Cross-Attention 注入高階音樂表徵（如和弦進行 Chord Progression、織體 Texture 編碼），實現可控的多軌編曲生成

### Methodology
- 使用 POP909 dataset（切分為固定小節長度的多軌片段，每拍 4 個 16 分音符步長）
1. **雙通道 Piano Roll 表徵（2-Channel Piano Roll Representation）**：
   - 將傳統單一二值矩陣拆分為 `Onset`（音符起始點）與 `Sustain`（音符延音）兩個 Channels，尺寸為 $2 \times T \times P$（$T$ 為時間步長，$P=128$ 為 MIDI 音高），解決連續相同音高音符無法區分邊界的問題
2. **2D UNet 擴散骨幹網路**：
   - 採用類似圖像生成的 2D UNet 對加噪後的 Piano Roll 預測噪聲 $\epsilon_\theta(x_t, t, c)$，利用二維捲積同時捕捉時間軸上的節奏規律與音高軸上的和聲結構
3. **控制機制融合**：
   - **Internal Control（Inpainting）**：在推論去噪的每一步 $t \to t-1$，將已知區域替換為對應噪聲程度的真實資料 $x_{t-1} \leftarrow M \odot x_{t-1}^{\text{known}} + (1 - M) \odot x_{t-1}^{\text{pred}}$，直接支援給定前後文（Past/Future Context）或給定旋律軌的音樂填補
   - **External Control（Cross-Attention）**：利用預訓練的音樂表徵編碼器（如 Chord Encoder / Polydis Texture Encoder）提取條件向量，透過 Cross-Attention 層注入 UNet 中間特徵圖，並搭配 Classifier-Free Guidance 調整控制強度

### Evaluation Metrics
1. **Pitch Class Histogram Entropy / Cross-Entropy**：評估生成片段與參考/前後文在音高分布與調性上的一致性
2. **Grooving Pattern Similarity (GS)**：計算每小節起始點（Onset）向量之間的相似度，衡量節奏律動的連貫性
3. **Chord Accuracy / Harmonicity**：評估生成伴奏與給定和弦條件或主旋律之間的和聲契合度
4. **Subjective Listening 
5.Test**：針對音樂性（Musicality）、自然度（Naturalness）與控制貼合度（Controllability）進行主觀聽測評分

## MUSIB: Musical Score Inpainting Benchmark

* EURASIP 2023

### Contribution
針對 music inpainting 任務，整理了 2 個 dataset 以及多個 evaluation metrics

## Content-based Controls For Music Large Language Modeling

> Lin, Xia, Jiang, Zhang — *ISMIR 2024*（arXiv:2310.17162）
> 模型名稱：**Coco-Mulla**｜[Code](https://github.com/Kikyo-16/coco-mulla-repo)｜[Demo](https://kikyo-16.github.io/coco-mulla/)

### Contribution

1. **把多種內容控制整合成一套方法**
    - 現有 text-to-music 模型（MusicGen、MusicLM）只能用文字描述 metadata 或高層語意（曲風、情緒），無法直接控制和弦進行這類音樂內容。MusicGen 的 melody 版本只吃單音旋律，也不能控制鼓。
    - 本文可以同時接受 **和弦（symbolic）**、**MIDI piano roll（symbolic）**、**鼓軌（acoustic）** 三種條件，再加上文字 prompt，條件之間可以任意組合。
2. **低資源、半監督的 PEFT 微調**
    - 提出參考 LLaMA-Adapter 設計的 **condition adaptor**，MusicGen（3.3B）全部凍結，只訓練約 **3.2%** 參數（$L=48$）。
    - 訓練集只有 **299 首**沒有任何標註的器樂曲（約 17 小時）。和弦、MIDI、鼓軌、beat 全部是用現成 MIR 工具抽出的 **pseudo label**，也不需要 text–audio 配對資料。
3. **可以做變奏生成與編曲**
    - 給一段複音 piano roll，再搭配文字 prompt，就能保留原曲的動機、walking bass、主旋律或對旋律，同時換成新的配器或風格（re-instrumentation）。
4. 這個 adaptor 理論上可以接到 **任何 Transformer-based 生成模型**，也可以接受任何組合的 content-based 條件。

### Methodology

:::info
**Base model**：text-only MusicGen-large
- EnCodec（RVQ）：32 kHz 音訊 → 50 Hz 離散 token
- T5 encoder：編碼文字
- Decoder：$N=48$ 層，每層 = causal self-attention + text cross-attention
:::

整體分成兩部分：**(1) Joint Embedding Encoder**、**(2) Condition Adaptor**。

#### 1. Joint Symbolic & Acoustic Embedding（逐 frame 對齊）

- **和弦表示** $c_i \in \mathbb{R}^{37}$：
$$
c_i =
\begin{cases}
[e(\text{root});\ e(\text{bass});\ m;\ 0], & \text{第 } i \text{ 個 frame 有和弦} \\
[\mathbf{0};\ \mathbf{0};\ \mathbf{0};\ 1], & \text{otherwise}
\end{cases}
$$
    - root、bass 為 12 維 one-hot，$m$ 是從 root 起算的 12 維 multi-hot chroma，表示和弦性質。
    - 這個設計能區分轉位，例如 `C:maj` 和 `C:maj/E`。

- **MIDI 表示**：128 維 piano roll 壓到 $d_1=12$ 維
$$
p'_i = W_p^\top p_i,\quad W_p \in \mathbb{R}^{128\times d_1}
$$

- **鼓軌表示**：Demucs 分離鼓 → EnCodec 編碼 → 通過 MusicGen **凍結的 input embedding** 得到 $h_i\in\mathbb{R}^{2048}$ → low-rank 投影
$$
h'_i = W_a^\top h_i,\quad W_a \in \mathbb{R}^{2048\times d_2},\ d_2=12
$$
    - 用連續 embedding 而不是離散 code，推論時碰到訓練集沒出現過的 code 也比較穩健。

- **Masking**：MIDI 與鼓 embedding 各自以 $r=0.4$ 的機率獨立換成可學習的 mask embedding $s^p_i, s^a_i$，讓推論時能接受任意條件組合。

- **融合**：
$$
z_i = W_e^\top\left([c_i;\ z^p_i;\ z^a_i] + z^{pos}_i\right) \in \mathbb{R}^d,\qquad
z = \{z_1,\dots,z_T\} \in \mathbb{R}^{T\times d}
$$

#### 2. Condition Adaptor（注入 self-attention）

- 在 decoder **最後 $L$ 層**，把 hidden 序列從 $T$ 擴成 $2T$。新增的 $T$ 個位置稱為 **condition prefix**，起點是可學習的 $H^p_0$。
- **Prefix 內部**（每層各學一組 $Z_l$）：
$$
Q^p_l, K^p_l, V^p_l = \text{QKV}(H^p_l + Z_l),\qquad
H^p_{l+1} = \text{SelfAttn}(Q^p_l, K^p_l, V^p_l)
$$
    - **不用 causal mask**，以便看到完整的條件上下文。**不看 EnCodec token**，並跳過 cross-attention。
- **音訊 token 部分**：
$$
S_l = \text{SelfAttn}(Q_l, K_l, V_l),\qquad
S'_l = \text{SelfAttn}(Q_l + Q^p_l,\ K^p_l,\ V^p_l)
$$
    - Query 用 $Q_l + Q^p_l$ 融合，讓 Q/K/V 比較相容。
    - 選 self-attention 而不是 cross-attention：控制條件比較接近音訊模態，不接近文字模態。
- **Zero-init gating**：
$$
H_{l+1} = \text{CrossAttn}(S_l + g_l \cdot S'_l,\ \text{text}),\quad g_l \text{ 初始為 } 0
$$
    - 訓練一開始模型等同於原本的 MusicGen，文字控制能力也因此保留。
- **可訓練參數**只有 $H^p_0,\ W_p,\ W_a,\ W_e,\ z^{pos},\ g_l$。

#### 3. 訓練設定

| 項目 | 設定 |
|---|---|
| 資料 | MUSDB18 150 首 + 網路 149 首（以 Pop 為主），共 17.12 hr |
| Pseudo label | 鼓：Demucs／和弦：Jiang et al. [22]／MIDI：Omnizart／beat：madmom |
| Text prompt | 從 {melodic music, catchy song, a song, music tracks} 隨機抽 |
| 硬體 | 4 × RTX8000 |
| 超參數 | lr 2e-3、batch 24 × 20 s、10 epochs（warm-up 2）、CE reconstruction loss |

### Evaluation Metrics

**測試設定**：RWC-POP-100 中 50 首（有和弦、beat、MIDI 標註），先用 Demucs 去人聲。條件分為 Chord-only／MIDI-only／Drums-only／Full 四組，每組對同一和弦換不同 prompt 生成 16 段 20 秒音訊，每組共 800 段。

| 指標 | 衡量什麼 | 怎麼算 |
|---|---|---|
| $\text{Chord}_{rec}$ ↑ | 和弦控制（root） | 用和弦辨識模型分析生成音訊，與條件比對 root 的 weighted recall |
| $\text{Chord}^*_{rec}$ ↑ | 和弦控制（完整和弦） | 同上，但要求完整和弦（含 quality）正確 |
| Beat $F_1$ ↑ | 節奏控制 | madmom beat tracking，與參考 beat 計算 F-measure |
| CLAP score ↑ | 文字控制 | 生成音訊與 prompt 在 CLAP 空間的相似度 |
| $\text{FAD}^*_{vgg}$ ↓ | 音質／分佈距離 | VGGish 特徵，與 **這 50 首 ground truth** 的 FAD |
| $\text{FAD}_{vgg}$ ↓ | 同上 | 與 RWC-POP-100 **另外 50 首** 的 FAD |

**Oracle**：辨識模型直接用在真實音訊上的分數（Chord 0.885／0.695、Beat 0.898），可視為指標上限。

#### 主要結果（$L=48$）

| | $\text{Chord}_{rec}$ | $\text{Chord}^*_{rec}$ | Beat $F_1$ | CLAP | $\text{FAD}^*_{vgg}$ | $\text{FAD}_{vgg}$ |
|---|---|---|---|---|---|---|
| Chord-only | 0.412 | 0.195 | – | 0.401 | 6.209 | 6.695 |
| MIDI-only | 0.649 | 0.406 | – | 0.381 | 7.105 | 7.094 |
| Drums-only | 0.530 | 0.267 | 0.856 | 0.360 | 3.845 | 4.933 |
| **Full** | **0.791** | **0.524** | **0.864** | 0.351 | **3.697** | **4.370** |
| MusicGen | – | – | – | **0.441** | 6.434 | 6.847 |
| Oracle | 0.885 | 0.695 | 0.898 | – | – | – |

- **Full 最好**：給的條件越多控制越準，MIDI 對和弦準確率幫助最大（0.412 → 0.649）。
- **CLAP 下降**（0.441 → 0.351）：內容條件越強，文字對齊越弱。條件和 prompt 衝突時，模型傾向聽從內容條件。
- **$L$ 消融**：$L$ 從 12 增加到 48，可訓練參數從 0.87% 增加到 3.20%，$\text{Chord}_{rec}$ 上升、CLAP 下降，呈現 **可控性與語意對齊的 trade-off**。
- **Gate 分析**：越深的層 $|g_l|$ 越大，代表 adaptor 主要作用在上層。作者推論下層負責高層語意，上層負責塑造細節內容。

<!-- :::warning
**論文中的小不一致**
- 4.1.1 節 MIDI 轉譜引用 [23]，5.1 節引用 [26]，兩者其實都是 Omnizart。
- Table 3 用 $\text{CLAP}^*_{scr}$，Table 2 用 $\text{CLAP}_{scr}$，文中沒有說明星號的差別。
::: -->

# Mini Experiments  & Results
  ## Exp1: 
  ## Exp2: 
   
   
# Decisions