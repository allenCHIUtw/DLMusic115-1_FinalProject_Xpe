# v5 評估：v5a2、v5a3 的指標與論文比較

這份說明對應專題報告「哼唱補全模型評估報告：指標意義與論文比較」，包含評估方式、指標定義、程式用法，以及報告裡每個數字是哪支程式算出來的。

- 只讀取 checkpoint 做推論，不訓練 v5a2、v5a3，也不改模型與主程式。
- 所有結果都來自**驗證集**，測試集沒有使用。
- 這組程式評估的是 v5a2 和 v5a3。v35 主幹 a_c 的評估見 [README.md](README.md)，那邊的 `metrics.py` 這裡也會用到。

## 受測模型

| Model | 訓練資料 | 和弦輸入 | checkpoint |
|---|---|---|---|
| v5a2 (Ours) | 原版 POP909 | 每小節一個 | `v5a2_best.pt` |
| v5a3 (Ours) | POP909-CL | 每個 16 分音符一個 | `v5a3_cl_best.pt` |

兩個 checkpoint 放在專題的 Google Drive，不在 git 裡，用 `--v5a2`、`--v5a3` 指定路徑。

## 兩種評估方式

兩種方式的正確答案不同，所以**兩邊的 F1 不能互相比較**。

| | 方式 A：補回原曲 | 方式 B：放進 B 曲哼唱 |
|---|---|---|
| 用途 | 和論文比較（含同場測試） | 主任務 |
| 做法 | A 曲挖空，由模型補回 | A 曲挖空，放進 B 曲的真人哼唱 |
| F1 的正確答案 | A 曲被挖掉的原旋律（不容許移調） | B 曲的正確旋律（容許整段移調） |
| A 曲 | POP909-CL 驗證集 87 首 | POP909-CL 驗證集 87 首 |
| B 曲 | 不使用 | HumTrans 驗證集 765 段，10 位歌手、25 首曲目 |
| 挖空長度 | 4 小節。同場測試 1,224 段；依 MIDI-RWKV 定義的比較 1,489 段 | 4 小節 689 組、2 小節 76 組 |
| 視窗 | 16 小節 | 16 小節 |

**同場測試**是方式 A 的嚴格版本：所有模型補同一批段落，用同一套指標。

- 段落是 POP909-CL 驗證集 87 首、1,224 段。每段前 6 小節＋挖空 4 小節＋後 6 小節，每 4 小節滑動一次，挖空處互不重疊。
- 前文、挖空處、後文都要有旋律。只比單音旋律，同一格有多個音時取最高音。
- 每個模型生成 3 次（種子 0、1、2）後取平均。
- 外部模型的微調版用和 v5a3 相同的訓練歌曲，另外留 5% 的訓練歌曲決定何時停止，完全不碰測試歌曲。

## 指標

每個指標只回答一個問題，沒有單一指標能代表「好聽」。

### 像不像指定的旋律

| 指標 | 回答的問題 | 怎麼算 | 方向 | 程式 |
|---|---|---|---|---|
| 哼唱遵循 F1（方式 B） | 聽得出是 B 曲嗎？ | 和 B 曲的正確旋律比，音高與起音都對才算對（起音容許 50 ms，也就是同一格）；容許整段移調 −36～+36 半音，取最好的一個。全部段落的配對數與音數加總後再算 F1 | 越高越好 | `evaluate_v5.note_counts`（`COnP`） |
| 只看音高 F1（方式 B） | 音的高低順序對嗎？ | 同上，但起音容許 5 秒，等於不看時間 | 越高越好 | 同上（`pitch_only`） |
| 原段還原 F1（方式 A） | 還原了多少原曲的音？ | 和 A 原段比，絕對音高相同且起音在同一格才算對；逐段算 F1 再平均 | 越高越像原曲 | `strict/common.f1`、`sota_compare.f1` |
| CP（內容相似度，MIDI-RWKV） | 用到的音和原段相近嗎？ | 每格的音級向量做半小節移動平均，再和原段逐格算餘弦相似度，取平均 | 越高越像原曲 | `sota_compare.cp` |
| D（旋律距離，Structure-Aware Infilling） | 旋律走向離原曲多遠？ | 照論文公開的 `melody_sim_DP` 逐格移植：對齊兩段音高序列，累加音級差；12 個移調取最小 | 越低越像原曲 | `strict/common.D` |
| D／音 | 平均每補一個音，離原曲多遠？ | D ÷ 補出的音數。本專題自訂，論文沒有 | 越低越像原曲 | `strict/common.rows`（`D_per`） |

F1 是精確率與召回率的調和平均：F1 = 2 × P × R ÷ (P + R)。精確率 P 是模型補出的音有多少是對的，召回率 R 是正確答案的音被找回多少。例如正確答案有 10 個音，模型補了 8 個、對 5 個，則 P = .625、R = .5、F1 = .556。

### 和前後文合不合

| 指標 | 回答的問題 | 怎麼算 | 方向 | 程式 |
|---|---|---|---|---|
| 和弦音比例（方式 B） | 補出的音有沒有落在當下和弦裡？ | 挖空區每一格，旋律、低音、和聲的音級落在當下和弦內的個數 ÷ 總個數；三個聲部一起算，用逐格和弦評分 | 越接近原曲越好 | `src/eval_v5a3.score`（`chord`） |
| 接縫（方式 B） | 進出補全段時會不會突然跳音？ | 左右接縫兩側最近起音的半音差，取平均 | 越接近原曲越好 | `src/validate.seam_jumps` |
| H（Structure-Aware Infilling） | 調性和前後文一致嗎？ | 補全段音級直方圖 p 對前後文音級直方圖 q 的交叉熵 −Σ p·log2 q；兩邊的 12 個音級次數先各加 .0001 | 越接近原曲越好；表中括號是逐段和原曲的差 | `strict/common.H` |
| GS（Structure-Aware Infilling） | 節奏型態和前後文像嗎？ | 補全段每小節 × 前後文每小節，比較 16 維起音向量相符的比例，取平均 | 越接近原曲越好；表中括號是逐段和原曲的差 | `strict/common.GS` |
| GS（MIDI-RWKV） | 補全段自己的節奏穩定嗎？ | 補全段內相鄰小節的起音型態，1 − 不同的格數 ÷（32 × 小節數）。官方格點是 32 分音符，分母照官方用 32 | 越高越規律 | `sota_compare.gs_adjacent` |
| H 差距（MIDI-RWKV） | 用音的集中程度和原曲差多少？ | 補全段與原段旋律音級熵（log2）的差的絕對值，逐段平均 | 越低越像原曲 | `sota_compare.table`（`PCHE`） |

兩篇論文都用 GS 這個名稱，但比較的對象不同，數值不能互比。同場測試的 H 與 GS 採用 Structure-Aware Infilling 的定義。

### 整體分布像不像真實音樂

| 指標 | 回答的問題 | 怎麼算 | 方向 | 程式 |
|---|---|---|---|---|
| D_P、D_D（方式 B） | 音高與音長的分布像原曲嗎？ | 挖空區內旋律＋低音的音符，和 A 原段比較直方圖的重疊面積 Σ min(p, q)。音高每半音一格，音長分 10 級 | 越高越像，1 = 一樣 | `metrics.polyffusion_oa` |
| FMD | 整批作品像真實音樂嗎？ | 用 CLaMP 2 取特徵，以 shrinkage 估計高斯分布，算兩組的 Fréchet 距離 | 越低越像 | 見下方 |
| FAD | 合成成聲音後，整批聽起來像真實音樂嗎？ | 以 FluidR3 GM 鋼琴音色、timidity 把 MIDI 合成音訊，響度統一，用 VGGish（不做 PCA）取特徵，算 Fréchet 距離 | 越低越像 | 見下方 |
| ACS（方式 B） | 這一段和 A 原曲有多相似？ | 和同一段 A 原曲的 CLaMP 2 特徵餘弦相似度 | 越高越像 A | `sota_compare.fmd` |

FMD 與 FAD 都看不出像不像 B，也不保證接得順，要和前兩類指標一起看。兩種方式的 FAD、FMD 設定不同，**數值不能跨方式比較**：

| | 方式 B（主任務） | 同場測試 |
|---|---|---|
| 合成的內容 | 旋律、低音、和聲三個聲部 | 只有旋律單軌，固定力度 80、100 BPM |
| 參考組 | POP909-CL 訓練集 2,500 段真實片段 | 測試段落自己的原曲，所以原曲為 0 |
| 範圍 | 整段 16 小節、只看補全段，兩種都算 | FAD 只算補出的 4 小節；FMD 算滿 16 小節 |
| 程式 | FMD：`sota_compare.py --fmd`；FAD：`fad.py fad` | `strict/fad_fmd.py` |

只看補出的 4 小節時，貼另一首歌的 FMD 會很低，因為那段本來就是真實音樂；它接不上前後文，要算滿 16 小節才看得出來。反過來，整段 FAD 連貼另一首歌都和原曲一樣低，所以 FAD 以補全段的數值為主。

### 空段與特殊情況

- **空段**（一個音都沒補）：官方 D 程式會回傳 0，等於滿分。這裡改成「原曲每個音都沒對到」的代價，官方算法另存為 `D_official`。H 照官方，本來就會給很差的分數；GS 照官方，另外列出空段比例。
- **D 會隨音數累加**：音補得越少分數越好，所以同場測試的檢定用 D／音，不用 D。
- **H、GS 本身沒有高低好壞**：要看逐段和原曲的差距（`dH`、`dGS`），越小越好。

## 統計檢定

- **以歌為單位重抽（bootstrap）**。方式 B 以 B 曲（HumTrans 曲目）為單位；同場測試以 A 曲為單位。同一首歌的段落一起抽，避免把相鄰段落當成獨立樣本。
- **方式 B**：F1、和弦音比例等用 2,000 次重抽（`src/validate.diff_ci`）。FMD、ACS 用 60 次（`fmd_boot.py`）。FAD 的次數由 `fad.py --boot` 設定，預設 200。
- **同場測試**：H、GS、D／音、F1 用 5,000 次重抽，成對比較（`strict/evaluate.py`）。FAD、FMD 用 100 次，所有模型共用同一組重抽，才能成對比較。
- **勝負表**：同一種輸入的所有檢定（含 FAD、FMD）一起做 Holm 校正，校正後 p < .05 才算勝或負，否則為平（`strict/summary.py`）。

## 檔案

| 程式 | 做什麼 | 輸出 |
|---|---|---|
| `evaluate_v5.py` | 方式 B 主任務：哼唱前端、放進 B 曲哼唱、用 A 自己的旋律做模擬哼唱補回 | `VALID.json`、`gen_pop909_cl_<條件>.npz` |
| `sota_compare.py` | 依 MIDI-RWKV 定義算 CP、GS、H 差距、F1（方式 A，1,489 段）；寫出方式 B 的 MIDI；`--fmd` 算方式 B 的 FMD 與 ACS | `restore.json`、`fmd.json`、`clamp2_{full,gap}.npz` |
| `fmd_boot.py` | 方式 B 的 FMD、ACS 信賴區間 | `fmd_ci_{full,gap}.json` |
| `fad.py` | 方式 B 的 FAD；另算方式 A（只給前後文，1,489 段）的 FAD 與 FMD，報告沒有使用 | `fad.json`、`fmd_restore.json` |
| `make_listen_axb.py` | 方式 B 的試聽頁（每位歌手 1 組，共 10 組），供之後聽測 | `index.html` 與 mp3 |
| `strict/common.py` | 同場測試的段落、指標、微調流程；直接執行會產生測試資料 | `data.npz` |
| `strict/gen_ours.py` | v5a2、v5a3 補同一批段落 | `gen/<系統>_s<種子>.npy` |
| `strict/gen_rwkv.py` | MIDI-RWKV | 同上 |
| `strict/gen_amt.py` | Anticipatory Music Transformer | 同上 |
| `strict/gen_ca2.py` | Composer's Assistant 2，含微調版 | 同上 |
| `strict/evaluate.py` | H、GS、D、D／音、F1 與檢定 | `metrics.json`、`rows.npz` |
| `strict/fad_fmd.py` | 同場測試的 FAD、FMD | `fad.json`、`fmd.json` |
| `strict/summary.py` | 整理成報告用的表格與勝負表 | `summary.md` |

## 報告的數字從哪裡來

| 報告章節 | 來源 |
|---|---|
| 主任務結果（哼唱遵循 F1、只看音高 F1、和弦音比例、接縫、D_P、D_D） | `evaluate_v5.py` → `VALID.json` 的 `replace_pop909_cl.conds["free:0"].table`，欄位 `COnP`、`pitch_only`、`chord`、`jump`、`D_P`、`D_D` |
| 主任務的 FMD、FAD、ACS | FMD 與 ACS：`sota_compare.py --fmd` → `fmd.json`；信賴區間：`fmd_boot.py`；FAD 與信賴區間：`fad.py fad` → `fad.json` 的 `axb/*` |
| 同場測試（只給旋律、旋律＋伴奏、再加和弦與哼唱）與勝負檢定 | `strict/summary.py` → `summary.md` 表 1–3 與勝負表 |
| 與 Structure-Aware Infilling 比較 | `summary.md` 最後的論文對照表；論文數值寫在 `summary.py` 的 `PAPERS` |
| 與 MIDI-RWKV、Polyffusion 比較 | `sota_compare.py` → `restore.json` 的 `restore_4`，列名 `v5a2 context`、`v5a3 context`、`另一首歌的片段` |

報告中標「未報告」的格子，是論文本身沒有公布該指標，不是我們沒算。

## 執行

### 環境

| 用途 | 主要套件 |
|---|---|
| v5a2、v5a3 推論與大部分指標 | torch、numpy、numba、mido（專案原本的環境即可） |
| 外部模型生成 | transformers 4.46、miditok 3.1、symusic 0.6、accelerate |
| FMD、ACS | `frechet_music_distance`（CLaMP 2 權重會自動下載） |
| FAD | torchaudio、soundfile、torchvggish（放在 `~/.cache/torch/hub/harritaylor_torchvggish_master`）；系統要有 `timidity` 與 `/usr/share/sounds/sf2/FluidR3_GM.sf2` |

資料路徑用環境變數指定：

    export POP909_ROOT=~/data/POP909-Dataset/POP909 POP909_CL_ROOT=~/data/POP909-CL-Dataset
    export HUMTRANS_ROOT=~/data/HumTrans_full                               # 要有 TRAIN（模擬哼唱的誤差）與 VALID
    export HUMTRANS_FILTERED_VALID=~/data/HumTrans_cnn/filtered_valid       # 只有哼唱前端會用到

以下指令都在專案根目錄執行。

### 方式 B：主任務

    python experiments/paper_metrics/evaluate_v5.py --v5a2 <v5a2_best.pt> --v5a3 <v5a3_cl_best.pt> \
        --old <a_c_s0–2 所在資料夾> --out runs/paper_metrics_v5_cl
    python experiments/paper_metrics/sota_compare.py --v5a2 <…> --v5a3 <…> \
        --axb runs/paper_metrics_v5_cl/gen_pop909_cl_free0.npz --out runs/sota_compare
    <fmd 環境> experiments/paper_metrics/sota_compare.py --fmd runs/sota_compare
    <fmd 環境> experiments/paper_metrics/fmd_boot.py --out runs/sota_compare --axb runs/paper_metrics_v5_cl/gen_pop909_cl_free0.npz --boot 60
    python experiments/paper_metrics/fad.py gen --v5a2 <…> --v5a3 <…> --out runs/sota_compare
    python experiments/paper_metrics/fad.py fad --out runs/sota_compare

- `--old` 是舊主幹 a_c 的權重，用來和新模型對照。不給就不比 a_c，但試聽頁 `make_listen_axb.py` 需要它。
- `sota_compare.py` 第一步同時算出 MIDI-RWKV 定義的那張表（`restore.json`）。
- 要先少量試跑，可以加 `--limit 20`。

### 同場測試

    cd experiments/paper_metrics/strict
    python common.py                                                        # 測試段落與 FAD、FMD 參考資料 -> data.npz
    python gen_ours.py --v5a2 <…> --v5a3 <…> --seeds 0 1 2                  # v5a2_*、v5a3_*（mel、mel_t1、ctx、ctx_t1、chord、hum）
    python gen_rwkv.py --repo <MIDI-RWKV> --hint ctx                        # rwkv_ctx
    python gen_amt.py --model <music-medium-800k>                           # amt_medium
    python gen_ca2.py --model <CA2 權重>                                    # ca2
    python gen_ca2.py --model <CA2 權重> --name ca2_ft --finetune 4         # ca2_ft
    python gen_ca2.py --model <CA2 權重> --name ca2_acc --acc               # ca2_acc
    python gen_ca2.py --model <CA2 權重> --name ca2_acc_ft --acc --finetune 4
    python evaluate.py
    <FAD 環境> fad_fmd.py fad --boot 100
    <fmd 環境> fad_fmd.py fmd --boot 100
    python summary.py                                                       # -> summary.md

報告裡的穩健性檢查（溫度對調、MIDI-RWKV 官方做法）另外需要：

    python gen_rwkv.py --repo <MIDI-RWKV> --hint ctx --temperature 0.2      # rwkv_ctx_t02
    python gen_rwkv.py --repo <MIDI-RWKV> --hint gt                         # rwkv_gt：照官方，把答案的音數、音長當提示
    python gen_rwkv.py --repo <MIDI-RWKV> --hint gt --ctx-bars 16           # rwkv_gt_c16
    python gen_amt.py --model <…> --name amt_t02 --temperature 0.2
    python gen_ca2.py --model <…> --name ca2_t02 --temperature 0.2

- 輸出預設在 `runs/strict_compare/`，可用環境變數 `STRICT_OUT` 換位置。
- `fad_fmd.py` 會跳過已經算過的系統，中斷後可以接著跑；加 `--check` 只做和官方實作的比對。
- `fad_fmd.py fmd` 一個程式約用 6 GB 記憶體，請一次只跑一個。

### 外部模型的權重

| Model | 來源 | 授權 |
|---|---|---|
| MIDI-RWKV | GitHub `christianazinn/MIDI-RWKV`（`midi_rwkv.pth` 與 `train/tokenizer/`）；`--repo` 指向整個 repo | MIT |
| Anticipatory Music Transformer | Hugging Face `stanford-crfm/music-medium-800k` | Apache-2.0 |
| Composer's Assistant 2 | GitHub `m-malandro/composers-assistant-REAPER` 的 v2.1.0 release，取出含 `config.json`、`pytorch_model.bin` 的資料夾 | MIT |

各模型的輸入格式與取樣設定照官方實作，細節寫在各 `gen_*.py` 開頭。Polyffusion 沒有列入同場測試：官方專案的權重下載連結已失效（2026-12-23 確認），也找不到備份，所以它的數值只能引用論文。

## 限制

- **只有驗證集**。這 87 首也用來挑過 v5a2、v5a3 的最佳權重，對 v5 稍有利。保留的測試集只能在定稿時跑一次。
- **和論文公布數值比較時**，指標定義相同，但資料版本與測試段落不同，只能參考。
- **同場測試的條件對各模型不完全對等**。只給旋律是 v5 沒訓練過的輸入；微調版 Composer's Assistant 2 只練第 7–10 小節這一種挖空位置；MIDI-RWKV 是否學過 POP909 無法確認。
- **溫度會影響結果**。各模型用自己的預設溫度。把 MIDI-RWKV 調成和 v5 相同的 0.2 後，H、GS、D／音和 v5a2 幾乎一樣，FMD 反而較好，只剩 F1 是 v5a2 較高（見 `summary.md` 表 4；這組沒有做檢定）。
- **F1 低不等於難聽**。補全沒有唯一解，好聽但不同的旋律也會得到低分。
- **FAD、FMD 不能跨任務或跨論文比較**。數值取決於參考組、特徵模型與合成音色。
- **歌手有重疊**。HumTrans 驗證集與訓練集有相同歌手，換成新歌手時表現可能較差。
- **尚未做聽測**。

## 沒有收進來的檔案

本機還有一支 `tan_metrics.py`，它算出的 H（2.35、2.36）與 D（37.03、39.06）已經作廢：D 用錯了論文的函式，H 的平滑常數是猜的。正確的算法在 `strict/common.py`，所以這支程式沒有收進來。
