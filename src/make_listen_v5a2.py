"""【V5A2】產生「試聽頁」：固定案例、事先轉成 mp3，開網頁就能聽，不需要 GPU 或伺服器，可以直接傳給別人。

每首歌做四組：切 2 填 2、切 4 填 4（長度相同），切 4 填 2、切 2 填 4（長度不同）。
案例由固定亂數種子從驗證集抽出，不挑結果。每個案例有六段可以比較：
    原曲 ／ 挖空 ／ 哼唱（模擬，聽到的就是模型拿到的輸入）／ V5A2 補全 ／ 不用哼唱 ／ 規則法（貼上＋自動對調）

    python src/make_listen_v5a2.py runs/<F4 或 full 的資料夾>                # → runs/listen_v5a2/index.html
    python src/make_listen_v5a2.py runs/<run> --songs 4 --seed 1 --sigma 1.0 --eta 0.5

限制（頁面上也會寫）：沒有真人自由哼唱的錄音，所以哼唱是由原旋律模擬的；n ≠ m 沒有標準答案，只能聽。
需要 lame（~/miniconda3/envs/DLMusic/bin/lame）把 wav 轉 mp3。
"""
import argparse
import html
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.POPloader_v5a2 import DATA_ROOT, HOLD, MEL, POP909FreeHum  # noqa: E402
from src.generate_v5a2 import render, write_wav  # noqa: E402
from src.infer_v5a2 import EditError, Editor  # noqa: E402

LAME = shutil.which("lame") or "/home/r14942135/miniconda3/envs/DLMusic/bin/lame"
CONFIGS = [(2, 2), (4, 4), (4, 2), (2, 4)]          # (切 n, 填 m)
CLIPS = [("original", "原曲", "切掉的那段原本的樣子"), ("cut", "挖空", "要補的地方是靜音"),
         ("hum", "哼唱（模擬）", "模型拿到的輸入：已剪頭尾、拉到該長度；音高和速度都有誤差"),
         ("fill", "V5A2 補全", "用哼唱補出旋律、低音、和聲"), ("nohum", "不用哼唱", "同一個模型，把哼唱關掉"),
         ("rule", "規則法", "直接貼上哼唱的音高＋自動移調；伴奏借自「不用哼唱」，只供試聽")]


def pick_cases(ed, n_songs, seed):
    """從驗證集的歌，固定種子抽 (歌, 全曲小節)；要求切口後 4 小節都有旋律，且前後文夠長。"""
    rng = np.random.default_rng(seed)
    val = POP909FreeHum("val", limit=1).song_ids
    out = []
    for sid in [val[i] for i in rng.permutation(len(val))]:
        base, found = 0, []
        for seg in ed.songs[sid]:
            tok = seg["tokens"]
            heard = (tok[:, :, MEL] < HOLD).sum(1)
            if len(tok) >= 20:
                found += [base + s for s in range(4, len(tok) - 8) if (heard[s:s + 4] >= 3).all()]
            base += len(tok)
        if found:
            out.append((sid, int(rng.choice(found))))
        if len(out) == n_songs:
            return out
    sys.exit(f"驗證集裡只找到 {len(out)} 首符合條件的歌")


def hum_notes(pitch, onset, K):
    """小段音高 (J,) -> [(起點, 長度, 音高, 力度)]，單位是 1/K 個 16 分格。"""
    notes, cur = [], None
    for j in range(len(pitch) + 1):
        ok = j < len(pitch) and np.isfinite(pitch[j])
        if cur and (not ok or onset[j]):
            notes.append((cur[0], j - cur[0], int(round(float(np.median(cur[1])))), 90))
            cur = None
        if ok and cur is None:
            cur = (j, [])
        if ok:
            cur[1].append(pitch[j])
    return notes


def mp3(wav, out):
    subprocess.run([LAME, "--quiet", "-m", "m", "-b", "56", str(wav), str(out)], check=True)
    wav.unlink()


def eval_table(path):
    """從評估結果讀出摘要表（沒有就略過）。"""
    if not path.exists():
        return ""
    conds = json.loads(path.read_text())["conds"]
    rows = []
    for c, label in (("aligned", "哼唱逐格對齊"), ("free:0", "自由速度、無變形"), ("free:0.5", "自由速度、中等變形"), ("free:1", "自由速度、強變形")):
        if c not in conds:
            continue
        t = conds[c]["table"]
        cell = lambda n: f"{t[n]['pitch']['mean']:.3f} ／ {t[n]['onF']['mean']:.3f}"
        rows.append(f"<tr><th scope=row>{label}</th><td>{cell('規則法')}</td><td>{cell('節奏量化')}</td><td>{cell('V5A1')}</td><td>{cell('F4·無哼唱')}</td><td><b>{cell('F4')}</b></td></tr>")
    return ("<table><thead><tr><th></th><th>規則法</th><th>節奏量化</th><th>V5A1（舊版）</th><th>V5A2 不用哼唱</th><th>V5A2 用哼唱</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


PAGE = """<!doctype html>
<html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hum2Edit V5A2 試聽</title>
<meta name="claude:search" content="A listening page for a research prototype that rewrites a cut-out section of a pop song from a hummed melody. Each case has audio players to compare the original, the gap, the simulated hum, the model's fill, a no-hum run and a simple rule baseline, plus a results table. Static page with mp3 clips; also called a demo or audio comparison page.">
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2733;--sub:#5d6b7a;--line:#d9dfe6;--accent:#1f6fb4;--warn:#fff4dd;--warnink:#6b4a00;--hero:#e8f1fa}
@media(prefers-color-scheme:dark){:root{--bg:#14181d;--card:#1c2229;--ink:#e6ebf0;--sub:#9aa7b4;--line:#323b45;--accent:#66aee8;--warn:#3a2f14;--warnink:#f1d89a;--hero:#1f2d3b}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 "Noto Sans TC","PingFang TC","Microsoft JhengHei",system-ui,sans-serif}
main{max-width:920px;margin:0 auto;padding:28px 18px 70px}
h1{font-size:1.55rem;margin:0 0 6px}h2{font-size:1.2rem;margin:34px 0 4px}h3{font-size:1.02rem;margin:0}
p{margin:0 0 12px}.sub{color:var(--sub);font-size:.92rem}
.note{background:var(--warn);color:var(--warnink);border-radius:9px;padding:12px 16px;margin:16px 0}
.note ul{margin:6px 0 0;padding-left:20px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left}thead th{color:var(--sub);font-weight:500}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin-top:14px}
.head{display:flex;flex-wrap:wrap;gap:8px;align-items:baseline;margin-bottom:6px}
.tag{font-size:.78rem;border:1px solid var(--line);border-radius:99px;padding:1px 10px;color:var(--sub)}
.clip{display:grid;grid-template-columns:minmax(120px,170px) 1fr;gap:4px 14px;align-items:center;padding:8px 0;border-top:1px solid var(--line)}
.clip.hero{background:var(--hero);margin:0 -10px;padding:8px 10px;border-radius:7px;border-top-color:transparent}
.clip b{font-weight:600}.clip small{display:block;color:var(--sub);font-size:.8rem;line-height:1.35}
audio{width:100%;height:38px}
details{margin-top:10px}summary{cursor:pointer;color:var(--accent);font-size:.9rem}
img{width:100%;border-radius:7px;background:#fff;margin-top:8px}
.mini{font-size:.85rem;color:var(--sub);margin:4px 0 0}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
@media(max-width:600px){.clip{grid-template-columns:1fr}}
</style>
<main>
<h1>用哼唱改寫一段旋律：試聽</h1>
<p class="sub">Hum2Edit V5A2。把歌裡的一段切掉，哼一段新旋律（不用跟節拍器），模型把它補成跟得上原曲的版本。</p>

<div class="note"><b>聽之前請先知道</b>
<ul>
<li><b>哼唱是電腦模擬的</b>，不是真人錄音：由原旋律加上速度變形和走音產生。頁面上沒有真人哼唱的片段；真人自由哼唱（不跟節拍）的錄音還沒有收。</li>
<li><b>案例是用固定亂數種子從驗證集抽的</b>，沒有挑過，所以有的聽起來不好，這是預期的。</li>
<li><b>長度不同的案例（切 4 填 2、切 2 填 4）沒有標準答案</b>，只能憑耳朵判斷，也沒有算分。切 2 填 4 的模擬哼唱取自原曲連續 4 小節，其中後面的小節和切口右側的旋律重疊，補出的旋律可能因此像右側。</li>
<li>聲音是簡單的合成器，沒有人聲。每段只聽切口前後各 2 小節。</li>
</ul></div>

<h2>數字上的表現</h2>
<p class="sub">驗證集 {n_windows} 個視窗、{n_songs} 首歌，模擬哼唱，切 2 或 4 小節填回同樣長度。每格是「音高正確率 ／ 起音 F1」，越高越好。</p>
<div class="scroll">{table}</div>
<p class="mini">哼唱逐格對齊時，V5A2 的音高和規則法、節奏量化差不多；哼唱越不對齊，V5A2 的優勢越大。「不用哼唱」也有一定分數，因為歌曲會重複，模型能從前後文猜出一部分。</p>
<p class="mini">換成真人哼唱（HumTrans，只有旋律、沒有伴奏）時，V5A2 的音高仍輸給節奏量化（0.311 對 0.380，自由速度、無額外變形）。</p>

{cards}
</main>
<script>
addEventListener("play",e=>document.querySelectorAll("audio").forEach(a=>a!==e.target&&a.pause()),true);
</script>
</html>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--songs", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eta", type=float, default=0.5, help="模擬哼唱的速度變形強度")
    p.add_argument("--sigma", type=float, default=1.0, help="模擬哼唱的走音強度")
    p.add_argument("--temperature", type=float, default=0.2, help="抽樣溫度；驗證集上 0.2 明顯好過 0.8")
    p.add_argument("--eval", type=Path, default=ROOT / "runs" / "eval_v5a2" / "A4_T0.2_val" / "result.json")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "listen_v5a2")
    a = p.parse_args()
    if not Path(LAME).exists():
        sys.exit("找不到 lame，無法轉 mp3")
    ed = Editor(a.checkpoint, a.data_root)
    if ed.model.hum_k < 1 or ed.version.startswith("V5A1"):
        sys.exit("請給 V5A2 的 checkpoint")
    a.out.mkdir(parents=True, exist_ok=True)
    cards = []
    for si, (sid, bar) in enumerate(pick_cases(ed, a.songs, a.seed), 1):
        cards.append(f"<h2>歌曲 {sid}（第 {bar} 小節起）</h2>")
        for n, m in CONFIGS:
            try:
                res = ed.edit(sid, bar, n, m, None, (None, None), a.eta, "keep", a.temperature, 10, a.seed, a.sigma)
            except EditError as e:
                print(f"略過 {sid} 切 {n} 填 {m}：{e}")
                continue
            tag = f"s{si}_{sid}_cut{n}_fill{m}"
            d = a.out / tag
            d.mkdir(exist_ok=True)
            ed.save(res, d, 2)
            K = res["K"]
            notes = hum_notes(*res["hum"], K)
            write_wav(d / "hum.wav", render([("HUM", notes, 1.0)], res["bpm"] * K, len(res["hum"][0])))
            for name, _, _ in CLIPS:
                mp3(d / f"{name}.wav", d / f"{name}.mp3")
            for f in list(d.glob("*.mid")) + [d / "info.json"]:
                f.unlink()
            same = n == m
            rows = "".join(
                f'<div class="clip{" hero" if name == "fill" else ""}"><div><b>{label}</b><small>{html.escape(desc)}</small></div>'
                f'<audio controls preload="none" src="{tag}/{name}.mp3" aria-label="{label}"></audio></div>'
                for name, label, desc in CLIPS)
            warn = "".join(f"<p class='mini'>⚠ {html.escape(w)}</p>" for w in res["warn"])
            cards.append(
                f'<section class="card"><div class="head"><h3>切 {n} 小節、填 {m} 小節</h3>'
                f'<span class="tag">{"長度相同" if same else "長度不同，沒有標準答案"}</span></div>'
                f'<p class="mini">{html.escape(res["source"])}；哼唱自動移調 {res["shift"]:+d} 半音；{res["bpm"]:.0f} BPM</p>{rows}{warn}'
                f'<details><summary>看圖：哼唱、原曲、補全、attention</summary>'
                f'<img loading="lazy" src="{tag}/result.png" alt="哼唱音高與原曲、補全的鋼琴捲簾圖"></details></section>')
            print(f"歌曲 {sid} 切 {n} 填 {m} 完成", flush=True)
    n_win = n_songs = "?"
    if a.eval.exists():
        meta = json.loads(a.eval.read_text())["conds"].get("free:0.5", {})
        n_win, n_songs = f"{meta.get('windows', '?'):,}", meta.get("songs", "?")
    page = PAGE
    for k, v in (("{table}", eval_table(a.eval)), ("{cards}", "\n".join(cards)), ("{n_windows}", str(n_win)), ("{n_songs}", str(n_songs))):
        page = page.replace(k, v)
    (a.out / "index.html").write_text(page, encoding="utf-8")
    (a.out / "README.txt").write_text(f"模型 {a.checkpoint.name}，種子 {a.seed}，eta {a.eta}，sigma {a.sigma}，temperature {a.temperature}\n"
                                      f"用 src/make_listen_v5a2.py 產生；開 index.html 即可\n")
    size = sum(f.stat().st_size for f in a.out.rglob("*") if f.is_file()) / 1e6
    print(f"完成：{a.out / 'index.html'}（{size:.1f} MB）")


if __name__ == "__main__":
    main()
