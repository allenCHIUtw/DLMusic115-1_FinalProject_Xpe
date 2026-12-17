# score2vocal：樂器譜 → 人聲／哼唱

像 MuseScore 4 換樂器那樣，把鋼琴、小提琴、小號的**譜**改成人聲聲部再發聲。輸入是符號資料，不是音訊音色轉換。
已併入主專案：`src/vocal_v3.py` 是接點，本資料夾不 import 主專案，可以單獨使用。

## 流程

```
.mid / .musicxml / .mscz
   │  io_score.py      讀譜（非 MIDI 先經 MuseScore 轉檔；移調樂器轉成實音）
   ▼
 Score ── select_part.py   ① 選聲部：skyline 主旋律／satb 四部
   ▼
 Notes ── singable.py      ② 可唱化：移八度或換調、併快速音、加換氣；超出音域會列在 report
   ▼
 Notes ── expression.py    ③ 表情：滑音、抖音、走音 σ → F0Curve
   ▼
RenderJob ─ render/         ④ 發聲
   ├ timidity   可用：SoundFont，聽得到滑音與走音（預設）
   ├ musescore  可用：照譜發聲，音準完全照譜
   ├ svs        可用：SoulX-Singer 歌聲合成，較接近真人（需先安裝）
   └ ddsp       未實作：f0 → 歌聲模型
```

## 使用

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt    # 第一次才需要
.venv/bin/python examples/make_examples.py                            # 產生測試譜
.venv/bin/python -m score2vocal examples/piano.mid   --source piano   --voice soprano
.venv/bin/python -m score2vocal examples/violin.mid  --source violin  --voice alto
.venv/bin/python -m score2vocal examples/trumpet.mid --source trumpet --voice tenor --sigma 1.5   # 走音的哼唱
.venv/bin/python -m score2vocal examples/piano.mid   --method satb
.venv/bin/python -m pytest -q
```

移調與伴奏：

```bash
.venv/bin/python -m score2vocal SONG.mid --part MELODY --transpose key --accompany
```

- `--transpose octave`（預設）：只移八度，調不變。`--transpose key`：允許換調（−6 到 +5 半音），超出音域的量相同時選換調最少的。
- `--accompany`：另外輸出人聲＋伴奏 `mix.*`。伴奏只跟著換調，不跟人聲移八度；鼓不移。
- 伴奏是譜上其他聲部（`accompany.py`）；只有一個聲部時，用沒被唱到的音（例如鋼琴左手）。

`--part MELODY` 可用聲部名稱指定，例如 POP909 的旋律軌。

每次輸出到 `outputs/<檔名>_<聲部>/`：

| 檔案 | 內容 |
|---|---|
| `vocal.mid` | 改好的人聲譜，可用 MuseScore 開啟 |
| `vocal_expr.mid` | 同上，加上 pitch bend |
| `f0_<聲部>.csv` | 每 10 ms 的音高，給 DDSP／歌聲合成 |
| `vocal.wav` | 合成結果 |
| `mix.mid`、`mix_expr.mid`、`mix.wav` | 人聲＋伴奏，有 `--accompany` 才輸出 |
| `report.json` | 換調與總移動半音數、併掉幾個音、換氣次數、超出音域的音 |

音域與來源樂器的預設值在 `configs/`。

## 需要的外部程式

- `timidity` ＋ SoundFont（預設 `/usr/share/sounds/sf2/FluidR3_GM.sf2`，可用 `SOUNDFONT` 覆寫）
- MuseScore 4：讀 MusicXML／mscz 與 `--renderer musescore` 才需要，可用 `MUSESCORE` 指定執行檔。
  這台電腦 PATH 上的 AppImage 4.7.3 輸出 WAV 會失敗，程式會優先用 `~/.local/opt` 的 4.7.7。

## POP909 試跑（909 首 MELODY 軌，目標女高音）

- 909 首都能處理；旋律音保留 99.4%。
- 超出音域的音（括號內是受影響的歌曲數）：

  | 目標 | 只移八度 | 允許換調 |
  |---|---|---|
  | 女高音 | 4.59%（613） | 0.42%（136） |
  | 女低音 | 6.80%（679） | 0.88%（282） |
  | 男高音 | 4.59%（613） | 0.42%（136） |
  | 男低音 | 2.91%（474） | 0.28%（93） |

- 35 首仍有超過 8 秒沒有換氣的樂句，其中 24 首是譜上本來就有 7.5 秒以上的長音。

## 歌聲合成（svs）

```bash
./setup_soulx.sh        # 安裝到 .venv-soulx/、third_party/、models/，約 10 GB
.venv/bin/python -m score2vocal SONG.mid --part MELODY --transpose key --accompany --renderer svs --syllable lu
```

- 模型：SoulX-Singer（Apache-2.0，https://github.com/Soul-AILab/SoulX-Singer ）。用 F0 曲線控制音高，所以 `--sigma` 的走音會傳進模型。
- 模型第一次載入約 20 秒，同一個程式裡之後每段約 2–3 秒（RTX 5070 Ti）。
- 音準（3 份測試譜、4 個聲部、12 次合成）：和目標 F0 的誤差中位數 6–11 音分。這是音高量測，音質仍要靠試聽。
- `--syllable`：哼唱的音節；`--singer`：`assets/singers/` 裡的參考歌聲，來源與授權見該資料夾的 README。

## 已知限制

- skyline 只看音高：主旋律休止時，會把伴奏的最高音當成旋律。
- satb 依排名分配，不處理聲部進行（平行五度、聲部跳動）。
- 快速音群整串併入前一個音，不會保留骨幹音。
- `timidity`、`musescore` 只有「啊」「嗚」音色，不像真人哼唱。
- 換氣長度、抖音、走音等參數是預設值，沒有用資料擬合。

## 下一步

1. 用真實的譜試聽，調整 `configs/`。
2. ② 可唱化：從規則改成用資料學（研究貢獻的主要位置）。
3. ③ 走音：接上 v3 的 `simulate_hum` 與擬合好的 θ_g，輸出同樣的 `F0Curve`。
4. ④ 試聽 `svs` 的音質，挑選音節與參考歌聲。

## 試聽頁

`examples/make_listen_page.py --root <POP909 資料夾> 723 849` 產生 `outputs/listen/index.html`，同一段並排原曲、人聲、哼唱和伴奏。
