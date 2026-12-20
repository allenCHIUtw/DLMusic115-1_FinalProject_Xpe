"""【V5A2】推論：選一首 POP909 歌，切 n 小節、填 m 小節，用自由哼唱決定新旋律（圖 (B)）。

哼唱不必跟節拍器：剪掉頭尾無聲後，拉成 m 小節的長度。m 由使用者指定，預設 m = n。

    python src/infer_v5a2.py runs/<run> --song 050 --bar 20 --cut 4                       # 沒有錄音：用原旋律模擬自由哼唱
    python src/infer_v5a2.py runs/<run> --song 050 --bar 20 --cut 4 --hum my_hum.wav       # 自己的錄音
    python src/infer_v5a2.py runs/<run> --song 050 --bar 20 --cut 2 --fill 4 --hum my_hum.wav --chord off
    python src/infer_v5a2.py runs/<run> --song 050 --bar 20 --cut 2 --fill 2 --chord "C:maj G:maj"

輸出（--out，預設 runs/infer_v5a2/<歌>_<小節>）
    result.png     matplotlib：哼唱音高、原曲與補全的鋼琴捲簾、照抄的 attention 與閘門（照抄模型才有）
    *.wav、*.mid   原曲片段、挖空、補全（有哼唱／無哼唱）、規則法
    full_song.mid  接好的整首（N − n + m 小節）

限制：整首 MIDI 是由 token 還原，只含 4/4 的小節，伴奏的八度與音色和原始 MIDI 不同；變速也以中位數 BPM 代替。
checkpoint 也可以給 V5A1（會以 K = 1、沒有時間偏好與照抄的方式執行），方便比較。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_degrade_v5a2 import DEFAULT_THETA, simulate_hum, token_notes  # noqa: E402
from dataloader.hum_draft_v5a2 import W_ALIGNED, base_draft, paste_tokens  # noqa: E402
from dataloader.hum_warp_v5a2 import WarpParams, make_hum, recording_to_bins  # noqa: E402
from dataloader.POPloader import parse_chord  # noqa: E402
from dataloader.POPloader_v5a2 import (DATA_ROOT, HOLD, MASK_ID, MEL, NO_HARM, NO_VEL, REST, STEPS_PER_BAR,  # noqa: E402
                                       STEPS_PER_BEAT, load_all, pack_hum, splice)
from Models.hum_chord_transformer_v5a2 import load_model  # noqa: E402
from src.generate_v5a2 import SR, infill, line_notes, parts_of, render, setup_plt, write_midi, write_wav  # noqa: E402

N_BARS = 16
EMPTY = (REST, REST, NO_HARM, NO_VEL)


class EditError(ValueError):
    """使用者可以自行修正的輸入問題。"""


def song_bpm(sid, root=DATA_ROOT):
    beats = np.loadtxt(Path(root) / sid / "beat_midi.txt")[:, 0]
    return float(np.clip(60 / np.median(np.diff(beats)), 30, 300))


def read_recording(wav):
    """錄音 -> 逐 frame 音高 dict（times、f0m、voiced、onsets、hop）。"""
    from dataloader.humtrans_audio_v5a2 import VOICED_TH, extract_f0
    f = extract_f0(str(wav), cache=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        f0m = 69 + 12 * np.log2(np.nan_to_num(f["f0"]) / 440.0)
    voiced = (f["voiced_prob"] > VOICED_TH) & np.isfinite(f0m)
    return {"times": np.arange(len(f0m)) * f["hop"], "f0m": np.where(np.isfinite(f0m), f0m, 0.0), "voiced": voiced,
            "onsets": f["onsets"], "hop": f["hop"]}


class Editor:
    """載入一次模型，可以重複編輯；infer 和 demo 共用。"""

    def __init__(self, checkpoint, data_root=DATA_ROOT, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.ck = load_model(checkpoint, self.device)
        self.root, self.songs = data_root, load_all(data_root)
        self.weights = self.ck.get("weights", W_ALIGNED)
        self.version = self.ck.get("version", "?") + (f" {self.ck['stage']}" if "stage" in self.ck else "")
        self.K = self.model.hum_k
        self.trained_bars = self.ck.get("mask_bars", [2, 4])

    def song(self, sid):
        sid = str(sid).zfill(3)
        if not self.songs.get(sid):
            raise EditError(f"找不到歌曲 {sid}，或整首不是 4/4")
        return sid, self.songs[sid]

    def locate(self, sid, bar):
        """全曲第 bar 個 4/4 小節 -> (段落 index, 段內小節)"""
        for j, seg in enumerate(self.songs[sid]):
            if 0 <= bar < len(seg["tokens"]):
                return j, bar
            bar -= len(seg["tokens"])
        raise EditError("小節編號超出這首歌的長度")

    def edit(self, song, bar, n, m=None, recording=None, rec_range=(None, None), eta=0.5, chord="keep",
             temperature=0.8, rounds=10, seed=0, sigma=0.0):
        """回傳 dict（視窗、補全結果、哼唱、畫圖用資料）。recording：read_recording 的輸出；None = 模擬哼唱。
        sigma：模擬哼唱的走音強度（V5A1 的退化 g，含隨機移調）；0 = 只有速度變形，音高完全正確。"""
        sid, segs = self.song(song)
        m = n if m is None else m
        j, s = self.locate(sid, bar)
        seg = segs[j]
        tokens, chords = seg["tokens"], seg["chord"]
        fill, chord_on, fill_text = None, True, "重複原本的和弦"
        if chord == "off":
            chord_on, fill_text = False, "不給和弦"
        elif chord != "keep":
            names = chord.split()
            if len(names) != m:
                raise EditError(f"和弦要剛好 {m} 個（每小節一個），現在有 {len(names)} 個")
            try:
                parsed = [parse_chord(c) for c in names]
            except (ValueError, KeyError, IndexError):
                raise EditError("有看不懂的和弦；寫法例：C:maj A:min G:7（N = 沒有和弦）") from None
            key = chords[min(s, len(chords) - 1)][2:]
            fill, fill_text = np.array([[*c, *key] for c in parsed]), chord
        try:
            win, wch, a, l, r = splice(tokens, chords, s, n, m, N_BARS, fill)
        except ValueError as e:
            raise EditError(str(e)) from None
        lo, hi = a * STEPS_PER_BAR, (a + m) * STEPS_PER_BAR
        L, x = hi - lo, win.reshape(-1, 4).astype(np.int64)

        rng, span, warn = np.random.default_rng(seed), None, []
        if recording is not None:
            hums = {}
            for K in {1, self.K}:
                p, o, span = recording_to_bins(recording["f0m"], recording["voiced"], recording["times"], recording["hop"],
                                               L, K, recording["onsets"], *rec_range)
                hums[K] = (p, o)
            if span is None:
                raise EditError("錄音裡找不到穩定的音高：可能太小聲、太短，或背景噪音太大")
            source = "你的哼唱"
            if span[1] - span[0] < 0.25 * m:
                warn.append(f"哼唱只有 {span[1] - span[0]:.1f} 秒，要填 {m} 小節可能太短")
        else:
            mel = tokens[s:s + m, :, MEL].reshape(-1).astype(np.int64)
            if len(mel) < L or not (mel < HOLD).any():
                raise EditError("這裡沒有足夠的原旋律可以模擬哼唱，請換一個小節或改用錄音")
            notes = token_notes(mel)
            pitch, onset = np.full(L, np.nan), np.zeros(L, bool)
            if sigma > 0:
                pitch, onset = simulate_hum(mel, self.ck.get("theta") or DEFAULT_THETA, sigma, rng)
            else:
                for b, e, q, _ in notes:
                    pitch[b:e], onset[b] = q, True
            warp = WarpParams(**self.ck["warp"]) if "warp" in self.ck else WarpParams()
            hums = {K: make_hum(pitch, onset, notes, L, K, 1, ("free", eta), warp, np.random.default_rng(seed))
                    for K in {1, self.K}}
            source = f"模擬的自由哼唱（原旋律，速度變形 {eta:g}" + (f"，走音 {sigma:g}）" if sigma > 0 else "，音高無誤差）")
        if m not in self.trained_bars:
            warn.append(f"這個模型訓練時只看過填 {', '.join(map(str, self.trained_bars))} 小節；填 {m} 小節的品質沒有保證")

        hum, draft, k = pack_hum(*hums[self.K], len(x), self.K, x[:, MEL], lo, hi, wch, self.weights)
        d, p = draft[:L * self.K], hums[self.K][0]
        both = (d >= 0) & np.isfinite(p)
        shift = int(round(float(np.median(d[both] - p[both])))) if both.any() else 0     # 實際移了幾個半音
        mask = np.zeros(len(x), bool)
        mask[lo:hi] = True
        batch = {key: torch.from_numpy(np.array(v))[None].to(self.device) for key, v in
                 dict(x=x, mask=mask, chord=wch.astype(np.int64), hum=hum, draft=draft).items()}
        gen = torch.Generator(self.device)
        out = {}
        for name, h in (("fill", True), ("nohum", False)):
            gen.manual_seed(seed)
            out[name] = infill(self.model, batch, chord_on, h, temperature, gen, rounds)[0].cpu().numpy()
        info = {}
        if self.model.copy is not None:
            with torch.no_grad():
                _, info = self.model(*(batch[q] for q in ("x", "mask", "chord", "hum", "draft")),
                                     torch.tensor([chord_on], device=self.device), aux=True)
            info = {"attn": info["attn"][0, lo:hi].float().cpu().numpy(), "g": info["g"][0, lo:hi].float().cpu().numpy()}
        rule = out["nohum"].copy()                      # 規則法只有旋律，伴奏借用「無哼唱」的結果，只供試聽
        rule[lo:hi, MEL] = paste_tokens(*hums[1], k)
        cut = x.copy()
        cut[lo:hi] = EMPTY
        whole = np.concatenate([np.concatenate([t["tokens"][:s], out["fill"][lo:hi].reshape(m, STEPS_PER_BAR, 4),
                                                t["tokens"][s + n:]]) if i == j else t["tokens"] for i, t in enumerate(segs)])
        orig = tokens[s - l:s + n + r].reshape(-1, 4)
        return {"song": sid, "bar": bar, "n": n, "m": m, "shift": shift, "bpm": song_bpm(sid, self.root), "source": source,
                "chord": fill_text, "warn": warn, "lo": lo, "hi": hi, "left": l, "right": r, "original": orig,
                "cut": cut, "fill": out["fill"], "nohum": out["nohum"], "rule": rule, "whole": whole.reshape(-1, 4),
                "hum": hums[self.K], "draft": draft[:L * self.K], "K": self.K, "recording": recording, "span": span,
                "version": self.version, **info}

    # ------------------------------------------------------------ 輸出

    def save(self, res, out, context=2):
        """寫出 WAV、MIDI、result.png；回傳 [(說明, 檔名)]。"""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        pad = context * STEPS_PER_BAR
        a = max(0, res["lo"] - pad)
        cutL = res["n"] * STEPS_PER_BAR
        clips = [("原曲", "original", res["original"][a:min(res["lo"] + cutL + pad, len(res["original"]))]),
                 ("挖空", "cut", res["cut"][a:res["hi"] + pad]),
                 ("補全：哼唱", "fill", res["fill"][a:res["hi"] + pad]),
                 ("補全：不用哼唱（對照）", "nohum", res["nohum"][a:res["hi"] + pad]),
                 ("規則法：貼上＋自動對調（伴奏借自上一項）", "rule", res["rule"][a:res["hi"] + pad])]
        files = []
        for label, name, seq in clips:
            parts = parts_of(seq)
            write_midi(out / f"{name}.mid", parts, res["bpm"])
            write_wav(out / f"{name}.wav", render(parts, res["bpm"], len(seq)))
            files.append((label, name))
        write_midi(out / "full_song.mid", parts_of(res["whole"]), res["bpm"])
        plot_result(res, out / "result.png", context)
        (out / "info.json").write_text(json.dumps(
            {k: res[k] for k in ("song", "bar", "n", "m", "shift", "bpm", "source", "chord", "warn", "version")},
            ensure_ascii=False, indent=1))
        return files


def _roll(ax, notes, off, color, label, **kw):
    for i, (t, d, p, _) in enumerate(notes):
        ax.barh(p, d / STEPS_PER_BAR, left=(t + off) / STEPS_PER_BAR, height=0.8, color=color, label=label if i == 0 else None, **kw)


def plot_result(res, path, context=2):
    plt = setup_plt()
    lo, hi, K = res["lo"], res["hi"], res["K"]
    has_attn = "attn" in res
    fig, axes = plt.subplots(3 + has_attn, 1, figsize=(12, 9 + 3 * has_attn),
                             gridspec_kw={"height_ratios": [1.1, 1.2, 1.5] + [1.3] * has_attn})
    # 1. 哼唱
    ax, rec = axes[0], res["recording"]
    if rec is not None:
        ax.plot(rec["times"], np.where(rec["voiced"], rec["f0m"], np.nan), color="#d98200", lw=1.5)
        ax.axvspan(*res["span"], color="#d98200", alpha=0.1)
        ax.set_xlabel("錄音時間（秒）；淺色區 = 剪掉頭尾無聲後拿來用的部分")
        ax.set_ylabel("MIDI 音高")
    else:
        p, o = res["hum"]
        u = (np.arange(len(p)) + 0.5) / K / STEPS_PER_BAR
        ax.plot(u, p, color="#d98200", lw=2)
        ax.plot(u[o], p[o], "o", color="#d98200", ms=4)
        ax.set_xlabel("頭尾對齊後的位置（小節）；圓點 = 起音")
        ax.set_ylabel("MIDI 音高")
    ax.set_title(f"① {res['source']}", loc="left", fontsize=10)
    # 2. 原曲、3. 補全
    pad = context * STEPS_PER_BAR
    for ax, seq, end, title in ((axes[1], res["original"], lo + res["n"] * STEPS_PER_BAR, f"② 原曲（切掉 {res['n']} 小節）"),
                                (axes[2], res["fill"], hi, f"③ 補全（填入 {res['m']} 小節），哼唱自動移調 {res['shift']:+d} 半音")):
        a, b = max(0, lo - pad), min(len(seq), end + pad)
        parts = parts_of(seq[a:b])
        _roll(ax, parts[2][1], a - lo, "#c5cbd3", "和聲")
        _roll(ax, parts[1][1], a - lo, "#8fa3b8", "低音")
        _roll(ax, parts[0][1], a - lo, "#1f6fb4", "旋律")
        ax.axvspan(0, (end - lo) / STEPS_PER_BAR, color="#c0392b", alpha=0.07)
        ax.set_xlim((a - lo) / STEPS_PER_BAR, (b - lo) / STEPS_PER_BAR)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel("MIDI 音高")
        ax.set_xlabel("小節（0 = 切口）")
        if ax is axes[2]:
            d = res["draft"].astype(float)
            d[d < 0] = np.nan
            ax.plot((np.arange(len(d)) + 0.5) / K / STEPS_PER_BAR, d, color="#d98200", lw=1.6, label="對調後的哼唱")
        ax.legend(fontsize=7, loc="upper right", ncol=4)
    if has_attn:
        ax = axes[3]
        A = res["attn"]
        ax.imshow(A.T, origin="lower", aspect="auto", cmap="magma", extent=(0, res["m"], 0, res["m"]),
                  vmax=max(1e-6, np.percentile(A, 99.5)))
        ax.grid(False)
        ax.set_xlabel("輸出位置（小節）")
        ax.set_ylabel("哼唱位置（小節）")
        ax.set_title("④ 照抄 attention（應大致沿對角線）；白線 = 閘門 g（右軸，0 = 照抄，1 = 模型自己決定）", loc="left", fontsize=10)
        ax2 = ax.twinx()
        ax2.plot((np.arange(len(res["g"])) + 0.5) / STEPS_PER_BAR, res["g"], color="w", lw=1.4)
        ax2.set_ylim(0, 1)
        ax2.grid(False)
        ax2.spines["right"].set_visible(True)
    fig.suptitle(f"歌曲 {res['song']}，第 {res['bar']} 小節起；{res['version']}；{res['chord']}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--song", default="050")
    p.add_argument("--bar", type=int, default=20, help="從全曲第幾個 4/4 小節開始切（0 起算）")
    p.add_argument("--cut", type=int, default=4, metavar="n", help="切掉幾小節；0 = 純插入")
    p.add_argument("--fill", type=int, metavar="m", help="填入幾小節，預設和 --cut 相同")
    p.add_argument("--hum", type=Path, help="自由哼唱錄音；不給就用原旋律模擬")
    p.add_argument("--hum-start", type=float, help="只用錄音第幾秒之後")
    p.add_argument("--hum-end", type=float, help="只用錄音第幾秒之前")
    p.add_argument("--eta", type=float, default=0.5, help="模擬哼唱的速度變形強度")
    p.add_argument("--sigma", type=float, default=0.0, help="模擬哼唱的走音強度（含隨機移調）；0 = 音高完全正確")
    p.add_argument("--chord", default="keep", help='keep = 重複原和弦；off = 不給和弦；或 "C:maj G:maj …"（每小節一個）')
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--rounds", type=int, default=10, help="MaskGIT 輪數；0 = 由左到右")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--context", type=int, default=2, help="試聽時前後各留幾小節")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.hum and not a.hum.exists():
        sys.exit(f"找不到錄音 {a.hum}")
    ed = Editor(a.checkpoint, a.data_root)
    try:
        res = ed.edit(a.song, a.bar, a.cut, a.fill, read_recording(a.hum) if a.hum else None, (a.hum_start, a.hum_end),
                      a.eta, a.chord, a.temperature, a.rounds, a.seed, a.sigma)
    except EditError as e:
        sys.exit(f"無法編輯：{e}")
    out = a.out or ROOT / "runs" / "infer_v5a2" / f"song{res['song']}_bar{a.bar}_cut{res['n']}_fill{res['m']}"
    ed.save(res, out, a.context)
    print(f"歌曲 {res['song']}：第 {a.bar} 小節起切 {res['n']}、填 {res['m']}；{res['source']}；哼唱自動移調 {res['shift']:+d} 半音；{res['bpm']:.0f} BPM")
    if res["span"]:
        print(f"使用錄音的 {res['span'][0]:.2f}–{res['span'][1]:.2f} 秒")
    for w in res["warn"]:
        print("⚠", w)
    print(f"圖、音檔與整首 MIDI 在 {out}/")


if __name__ == "__main__":
    main()
