"""A×B 試聽檔：A 曲（POP909-CL val）挖空 4 小節，放進 B 曲的真人哼唱（HumTrans VALID）。用已存檔的生成結果，不重新生成。

選段：每位歌手用固定亂數抽 1 組，共 10 組，不看分數。每段播前 2 小節 → 4 小節補全 → 後 2 小節（100 BPM，約 19 秒）。
音色：旋律 = 長笛、伴奏 = 鋼琴（FluidR3 GM，timidity 合成），所有版本相同；音量各自正規化到同一響度。

    python experiments/paper_metrics/make_listen_axb.py --axb runs/paper_metrics_v5_cl/gen_pop909_cl_free0.npz --out runs/listen_axb
"""
import argparse
import html
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import mido
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]
import evaluate_v5 as E  # noqa: E402
from dataloader.humtrans_audio_v5a3 import best_segment, hum_grid, list_pairs  # noqa: E402
from src.generate_v5a3 import parts_of, write_midi  # noqa: E402

SF2, BPM, BAR, CTX = "/usr/share/sounds/sf2/FluidR3_GM.sf2", 100, 16, 2
SYSTEMS = (("original", "A 原曲", "沒有挖空，真實音樂的參考"), ("rule", "直接貼上哼唱", "不用模型；伴奏沿用 A"),
           ("v5a2_hum", "v5a2", "哼唱＋和弦"), ("v5a3_hum", "v5a3", "哼唱＋和弦"), ("a_c_hum", "舊主幹 a_c", "哼唱＋和弦"),
           ("v5a3_nohum", "v5a3 不給哼唱", "只給和弦，看哼唱有沒有作用"))


def loud(src, dst, extra=()):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *extra, "-i", str(src), "-af", "loudnorm=I=-18:TP=-1.5,aresample=44100",
                    "-ac", "1", "-b:a", "160k", str(dst)], check=True)


def synth(parts, dst, cfg, tmp):
    """parts -> mp3；同時留下 .mid。旋律軌用長笛。"""
    mid = dst.with_suffix(".mid")
    write_midi(mid, parts, BPM)
    m = mido.MidiFile(mid)
    for ch, t in enumerate(m.tracks):
        t.insert(1 if t and t[0].is_meta else 0, mido.Message("program_change", channel=ch, program=73 if ch == 0 else 0, time=0))
    m.save(mid)
    wav = tmp / "x.wav"
    subprocess.run(["timidity", "-c", str(cfg), "-Ow", "-s", "44100", "-o", str(wav), str(mid)], check=True, capture_output=True)
    loud(wav, dst)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--axb", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    recs = E.load_fine("VALID")
    W, z = E.pair_windows(recs, "pop909_cl"), np.load(a.axb)
    assert [w["name"] for w in W] == list(z["names"])
    by, paths = {r["name"]: r for r in recs}, {n: (w, m) for n, w, m in list_pairs(split="VALID")}
    rng, picks = np.random.default_rng(a.seed), []
    for singer in sorted({w["name"][:3] for w in W}):
        picks.append(int(rng.choice([i for i, w in enumerate(W) if w["name"][:3] == singer and w["m"] == 4])))
    items = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cfg = tmp / "t.cfg"
        cfg.write_text(f"soundfont {SF2}\n")
        for q, i in enumerate(picks, 1):
            w, d = W[i], a.out / f"{q:02d}_{W[i]['name']}_x_{W[i]['song']}"
            d.mkdir(exist_ok=True)
            lo, hi = np.flatnonzero(w["a"]["mask"])[[0, -1]] + (0, 1)
            s0, s1 = max(0, lo - CTX * BAR), min(len(w["a"]["mask"]), hi + CTX * BAR)
            wav, mid = paths[w["name"]]
            g, rec = hum_grid(wav, mid), by[w["name"]]
            coarse = np.where(np.isfinite(rec["pitch"]).reshape(-1, 4).mean(1) >= 0.5, 60.0, np.nan)
            s = best_segment(rec["tokens"], coarse, hi - lo)                                  # 和 pair_windows 相同
            assert np.array_equal(rec["tokens"][s:s + hi - lo], w["ref"])
            t0, t1 = max(0.0, g["edges"][s] + g["lag"]), g["edges"][s + hi - lo] + g["lag"]
            loud(wav, d / "0_hum.mp3", ("-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}"))
            ref = np.tile([128, 129, 0, 5], (hi - lo, 1))
            ref[:, 0] = w["ref"]
            if ref[0, 0] == 128:
                ref[0, 0] = 129
            synth(parts_of(ref, False), d / "1_B_melody.mp3", cfg, tmp)
            row = {"dir": d.name, "singer": w["name"][:3], "b": w["name"], "a": str(w["song"]), "gap": [(lo - s0) * 0.15, (hi - s0) * 0.15], "sys": []}
            for n, (k, label, note) in enumerate(SYSTEMS, 2):
                seq = z[k][i][s0:s1]
                synth(parts_of(seq), d / f"{n}_{k}.mp3", cfg, tmp)
                f = E.row_replace((z[k][i], w["a"]["target"], w["a"]["mask"], w["a"]["chord_ref"], w["ref"]))
                r = lambda m: f[m][0] / f[m][1] if f[m][1] else float("nan")
                row["sys"].append({"file": f"{n}_{k}.mp3", "label": label, "note": note, "f1": r("COnP"), "chord": r("chord_mel")})
            items.append(row)
            print(d.name, " ".join(f"{x['label']} F1 {x['f1']:.2f} 和弦音 {x['chord']:.2f}" for x in row["sys"]), flush=True)
    (a.out / "items.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))
    page(a.out, items)


def page(out, items):
    esc = html.escape
    def player(src, gap=None):
        g = f' data-a="{gap[0]:.2f}" data-b="{gap[1]:.2f}"' if gap else ""
        return f'<div class="pl"{g}><audio controls preload="none" src="{esc(src)}"></audio><span class="st"></span></div>'
    body = []
    for q, r in enumerate(items, 1):
        rows = "".join(f'<tr><th>{esc(s["label"])}<small>{esc(s["note"])}</small></th><td>{player(r["dir"] + "/" + s["file"], r["gap"])}</td>'
                       f'<td class="n">{s["f1"]:.2f}</td><td class="n">{s["chord"]:.2f}</td></tr>' for s in r["sys"])
        body.append(f'<section><h2>第 {q} 組</h2><p class="meta">A 曲 POP909-CL #{esc(r["a"])}，B 哼唱 {esc(r["b"])}（{"女" if r["singer"][0] == "F" else "男"}聲）</p>'
                    f'<div class="src"><div><b>B 真人哼唱</b>{player(r["dir"] + "/0_hum.mp3")}</div><div><b>B 的正確旋律</b>{player(r["dir"] + "/1_B_melody.mp3")}</div></div>'
                    f'<div class="tw"><table><thead><tr><th>版本</th><th>播放</th><th class="n">像 B（F1）</th><th class="n">旋律和弦音</th></tr></thead><tbody>{rows}</tbody></table></div></section>')
    (out / "index.html").write_text(f"""<!DOCTYPE html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>哼唱補全試聽：A 曲挖空，放進 B 的哼唱</title><style>
:root{{--bg:#fff;--fg:#1d2329;--mut:#5d6873;--line:#d9dee3;--hot:#b3470f}}
@media(prefers-color-scheme:dark){{:root{{--bg:#15191d;--fg:#e6eaed;--mut:#9aa5af;--line:#333b43;--hot:#ff9a5c;color-scheme:dark}}}}
body{{background:var(--bg);color:var(--fg);font:16px/1.6 system-ui,"Noto Sans TC",sans-serif;max-width:900px;margin:0 auto;padding:24px 16px 64px}}
h1{{font-size:1.5rem;line-height:1.3}}h2{{font-size:1.15rem;margin:40px 0 0}}.meta,small{{color:var(--mut)}}.meta{{margin:0 0 12px}}small{{display:block;font-weight:400}}
.src{{display:flex;flex-wrap:wrap;gap:16px;margin-bottom:12px}}.src b{{display:block}}.tw{{overflow-x:auto}}table{{border-collapse:collapse;width:100%}}
th,td{{text-align:left;padding:8px 10px 8px 0;border-bottom:1px solid var(--line);vertical-align:middle}}.n{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
audio{{height:36px;width:290px;max-width:100%;display:block}}.st{{font-size:.85rem;color:var(--mut);display:block;min-height:1.4em}}.st.on{{color:var(--hot);font-weight:600}}
</style><h1>哼唱補全試聽：A 曲挖空 4 小節，放進 B 的哼唱</h1>
<p>每段是「A 前 2 小節 → <b>補進去的 4 小節</b> → A 後 2 小節」。播放到補進去的部分時，播放器下方會標示。旋律用長笛，伴奏用鋼琴。</p>
<p>聽的時候留意三件事：旋律像不像 B 的哼唱（調可以不同）、旋律和伴奏合不合、進出接縫順不順。</p>
<p class="meta">10 組是每位歌手隨機抽 1 段，沒有挑選。「像 B」是起音＋音高 F1，已容許整段移調；兩個數字只算補進去的 4 小節。</p>
{"".join(body)}
<script>
const all=[...document.querySelectorAll('audio')];
all.forEach(a=>{{const p=a.parentNode,s=p.querySelector('.st'),A=+p.dataset.a,B=+p.dataset.b;
a.addEventListener('play',()=>all.forEach(o=>o!==a&&o.pause()));
if(p.dataset.a)a.addEventListener('timeupdate',()=>{{const t=a.currentTime,on=t>=A&&t<B;s.classList.toggle('on',on);s.textContent=t<A?'A 前文':on?'補進去的 4 小節':'A 後文'}});}});
</script></html>""", encoding="utf-8")


if __name__ == "__main__":
    main()
