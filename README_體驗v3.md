# 如何體驗 v3：哼一段旋律，讓模型把挖掉的音樂補回來

v3 是一個小型實驗模型。給它一首歌，挖掉中間 2 或 4 小節，再給它這段的**和弦**和一段**哼唱**，
它會補出旋律和伴奏。架構圖見 `hum_chord_infilling_v3.png`，實驗細節見 `README_v3.md`。

---

## 方法一：只想聽（不用裝任何東西）

拿到 `runs/demo_v3/Hum-to-Inpaint_demo.html` 這一個檔，用 Chrome 打開就能播放（音檔已內嵌）。
檔案在遠端伺服器上的話，在 VSCode 檔案列表對它按右鍵選「Download」，下載到本機再打開。

操作順序：選歌曲 → 聽**原曲** → 聽**切除後** → 切換不同的哼唱風格，比較**補回結果**。

| 哼唱風格 | 意思 | 聽的重點 |
|---|---|---|
| 乾淨哼唱（σ = 0） | 原曲旋律本身，只拿掉絕對音高 | 最好的情況：能不能還原原曲旋律 |
| 一般哼唱（σ = 1.15） | 模擬一般真人的哼唱誤差 | 有誤差時還跟不跟得上 |
| 走音哼唱（σ = 2.5） | 大量走音、漏音、節奏不穩 | 哪裡開始崩掉 |
| 真人哼唱 | 別首歌的真人錄音 | 補出來的旋律有沒有改走哼唱的方向 |
| 不哼 | 只給和弦 | 對照組 |

---

## 方法二：程式在遠端伺服器上（VSCode Remote SSH）

遠端的 HTML 不能直接用本機 Chrome 打開，要先開一個小網頁伺服器。在專案根目錄執行：

```bash
conda activate env01
python -m http.server 8765 --bind 127.0.0.1 --directory runs/demo_v3
```

然後在本機瀏覽器打開：<http://localhost:8765/Hum-to-Inpaint_demo.html>

- VSCode 通常會自動轉發這個 port；沒有的話，在「PORTS」分頁手動加入 8765。
- 顯示 `Address already in use` 代表已經有伺服器在跑，直接打開網址即可，或換一個 port。
- 看完用 `Ctrl+C` 關掉。

同一個資料夾裡還有：`showcase.html`（精簡版）、`index.html`（完整版）。

---

## 方法三：自己生成新的片段

需要：`env01` 環境、POP909、HumTrans、訓練好的模型（路徑見 `README_v3.md` 的「環境」）。以下指令都在專案根目錄執行。

### 產生一組新的 demo

```bash
conda activate env01
python src/demo_v3.py runs/v3_rel_lam0.5_s0_thfit \
  --fit runs/hum_fit_v3/fit.json --n 4 --seed 7 --out runs/demo_mine
python -m http.server 8765 --bind 127.0.0.1 --directory runs/demo_mine
```

打開 <http://localhost:8765/index.html>。

| 參數 | 作用 | 預設 |
|---|---|---|
| `--seed` | 換一批歌曲片段 | 1 |
| `--n` | 片段數 | 4 |
| `--heavy` | 走音哼唱的嚴重度 σ | 2.5 |
| `--temperature` | 越高越有變化，越低越保守 | 0.8 |
| `--context` | 遮罩前後各播幾小節 | 2 |
| `--bpm` | 播放速度 | 90 |
| `--out` | 輸出資料夾（指定新資料夾才不會蓋掉現有 demo） | `runs/demo_v3` |

### 比較「有無和弦／有無哼唱」

```bash
python src/generate_v3.py runs/v3_rel_lam0.5_s0_thfit --n 4 --sigma 1.15 --out runs/listen_mine
```

會並排產生四種條件：都不給、只給和弦、只給哼唱、兩者都給。

### 比較不同模型

把 checkpoint 路徑換掉就好：

| 模型 | 差異 |
|---|---|
| `runs/v3_rel_lam0.5_s0_thfit` | 主要模型（相對和弦＋風格 loss） |
| `runs/v3_abs_lam0.5_s0_thfit` | 絕對和弦 |
| `runs/v3_rel_lam0_s0_thfit` | 不加風格 loss |

每段輸出都有 WAV 和 MIDI，MIDI 可以拖進 DAW 換音色再聽。

---

## 目前做不到的事

- **不能直接用你自己的哼唱錄音。** 真人哼唱只讀 HumTrans 資料集（錄音要搭配 MIDI 標註），還沒有「上傳錄音」的入口。
- **不能用任意歌曲。** 輸入限 POP909 的 test 歌曲（鋼琴編曲、16 分音符格點）。
- **沒有即時互動介面**，都是先生成、再播放。

## 聽的時候要知道

- 聲音是程式合成的簡易音色，音質不代表模型能力。
- 哼唱只提供旋律走向（相對音高），調性由前後文和模型自己判斷，偶爾會推錯。
- 真人哼唱的旋律跟隨比例約 0.30（沒哼唱時約 0.15）：看得出有跟著走，但不是照抄。
- 模型只用幾百首歌訓練，偶爾會有不自然的接縫或重複。

## 授權

HumTrans 為 CC BY-NC 4.0（限非商業用途，需標示來源）。demo 內含其真人錄音，請勿商用或公開散布。
