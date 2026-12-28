"""【V5A4】補全（infill）、token → 音符 → MIDI／WAV，以及各腳本共用的 matplotlib 設定。

V5A4 新增 infill_v5a4（設計稿 (B)「每一輪怎麼決定音符」）；infill 保留 V5A3 的做法。DecodeCfg() 的預設值全部是
中性值，此時 infill_v5a4 和 infill 逐位元相同（python src/generate_v5a4.py --selftest <run> 會檢查）。

    移調（只做一次）  式 (40) 先驗 log π(k)＋式 (41) 用模型重排：S(k) = log π(k) + wᵀf(k) + λ·mean_t log p_θ(q̂_t + k | 起音)
    每一輪
        旋律 ①  少聽和弦：log p̃ = log p(h,∅) + s_c^mel [log p(h,c) − log p(h,∅)]（式 50）；s_h ≠ 1 時多一次 p(∅,∅)（式 45）
        旋律 ②  照抄哼唱音高：式 (25)，閘門與照抄分佈取自「有和弦」那一次
        旋律 ③  混入哼唱草稿：logit p̃_t(q_t) += κ_t，κ_t = κ0 + κ1·1[q_t ∈ tones(c_t) ∪ {HOLD, REST}]（式 43、51）
        伴奏    低音、和聲、力度照常聽和弦（s_c = 1），各軌可用不同溫度 T_k（式 44）
        逐輪填補  同 V5A3（式 16）

取樣規則與渲染複製自 generate_v5a1.py；infill 多了 draft（音高照抄用）。給 eval、infer、demo 引用，沒有單獨的指令。
"""
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mido
import numpy as np
import torch
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.POPloader_v5a4 import (BASS, HARM, HOLD, MEL, NO_HARM, NO_VEL, REST, STEPS_PER_BEAT, VEL,  # noqa: E402
                                       vel_center)
from dataloader import hum_draft_v5a4 as HD  # noqa: E402
from Models.hum_chord_transformer_v5a4 import PitchCopy  # noqa: E402

SR = 22050
HARM_LOW = 55          # 和聲音級放在 G3–F#4
HARM_MAX_LEN = 8


def setup_plt():
    """不需要螢幕的 matplotlib，字型可顯示中文。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK TC", "Noto Sans CJK JP", "Droid Sans Fallback", "DejaVu Sans"],
                         "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 130})
    return plt


def _sample_cells(logits, prev, prev_known, temperature, gen):
    """對一批格子（N 個）各抽一個複合 token；回傳 (tokens (N, 4), 信心 (N,))。

    信心 = Σ_k log max_v p^k(v)（v5 式 16 的「最有把握」，四個 stream 相加）。
    限制：前一格已知且是休止時不能 HOLD；這格有起音時力度不能是「無」，沒有起音時力度一定是「無」。
    """
    out, conf = [], 0.0
    for k in (MEL, BASS, HARM):
        lg = logits[k].float()
        conf = conf + lg.log_softmax(-1).max(-1).values
        lg = lg / temperature
        if k != HARM:
            lg[:, HOLD] = torch.where(prev_known & (prev[:, k] == REST), -torch.inf, lg[:, HOLD])
        out.append(torch.multinomial(lg.softmax(-1), 1, generator=gen).squeeze(1))
    onset = (out[0] < HOLD) | (out[1] < HOLD) | (out[2] != NO_HARM)
    lg = logits[VEL].float()
    conf = conf + lg.log_softmax(-1).max(-1).values
    lg = lg / temperature
    lg[:, NO_VEL] = torch.where(onset, -torch.inf, lg[:, NO_VEL])
    v = torch.multinomial(lg.softmax(-1), 1, generator=gen).squeeze(1)
    return torch.stack([*out, torch.where(onset, v, NO_VEL)], -1), conf


@torch.no_grad()
def infill(model, batch, chord_on=True, hum_on=True, temperature=0.2, gen=None, rounds=10):
    """補全遮罩區，回傳 (B, T, 4)。batch：x、mask、chord（逐格）、hum、draft（已在 device 上）。

    rounds=0  由左到右逐格；rounds=R  MaskGIT 式（式 16）：第 r 輪後仍遮住 ⌈|M| cos(πr / 2R)⌉ 格
    """
    model.eval()
    x, mask, chord, hum, draft = (batch[k] for k in ("x", "mask", "chord", "hum", "draft"))
    dev, B = x.device, len(x)
    flag = lambda v: torch.full((B,), v, dtype=torch.bool, device=dev) if isinstance(v, bool) else v
    chord_on, hum_on = flag(chord_on), flag(hum_on)

    def run(seq, sel):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            return model(seq, mask, chord, hum, draft, chord_on, hum_on, select=sel)

    seq, total = x.clone(), mask.sum(1)
    if not rounds:
        pos = mask.cumsum(1) - 1
        for j in range(int(total.max())):
            sel = mask & (pos == j)
            b, t = sel.nonzero(as_tuple=True)
            seq[b, t] = _sample_cells(run(seq, sel), seq[b, t - 1], torch.ones_like(b, dtype=torch.bool), temperature, gen)[0]
        return seq
    todo = mask.clone()                                     # 還沒定案的格子
    for r in range(1, rounds + 1):
        if not todo.any():
            break
        b, t = todo.nonzero(as_tuple=True)
        tok, conf = _sample_cells(run(seq, todo), seq[b, t - 1], ~todo[b, t - 1], temperature, gen)
        remain = (total * math.cos(math.pi * r / (2 * rounds))).ceil().long() if r < rounds else torch.zeros_like(total)
        n_fix = (todo.sum(1) - remain).clamp(min=1)
        score = torch.full(mask.shape, -torch.inf, device=dev)
        score[b, t] = conf.float()
        fix = todo & (score.argsort(1, descending=True).argsort(1) < n_fix[:, None])
        keep = fix[b, t]
        seq[b[keep], t[keep]] = tok[keep]
        todo &= ~fix
    for k in (MEL, BASS):                                   # 平行抽樣後，把「休止後接 HOLD」改成休止
        col = seq[..., k]
        for j in range(1, col.size(1)):
            col[mask[:, j] & (col[:, j] == HOLD) & (col[:, j - 1] == REST), j] = REST
    return seq


# ---------------------------------------------------------------- V5A4 推論

@dataclass
class DecodeCfg:
    """V5A4 推論的可調參數。預設 = V5A3。"""
    temps: tuple = (0.2, 0.2, 0.2, 0.2)    # 式 (44) 各軌溫度 T_k（旋律、低音、和聲、力度）
    s_c: tuple = (1.0, 1.0, 1.0, 1.0)      # 式 (50) 各軌和弦引導強度；設計稿：旋律 ∈ [0, 1)、伴奏 = 1
    s_h: float = 1.0                       # 式 (45) 哼唱引導強度；≠ 1 時每輪多一次 forward
    kappa0: float = 0.0                    # 式 (43)、(51) 草稿權重
    kappa1: float = 0.0
    lam: float = 0.0                       # 式 (41) 模型重排移調的權重；0 = 不重排
    k_prior: object = None                 # 式 (40) (len(KS),) 的 log π(k)；None = 均勻（退回式 26）
    k_weights: tuple = HD.W_ALIGNED        # 式 (26) 的特徵權重
    rounds: int = 10

    def guided(self):
        return self.s_h != 1 or any(v != 1 for v in self.s_c)

    def rerank(self):
        return self.lam != 0 or self.k_prior is not None

    def draft_mix(self):
        return self.kappa0 != 0 or self.kappa1 != 0

    def describe(self):
        return {"temps": list(self.temps), "s_c": list(self.s_c), "s_h": self.s_h, "kappa0": self.kappa0, "kappa1": self.kappa1,
                "lam": self.lam, "k_prior": self.k_prior is not None, "rounds": self.rounds}


def add_decode_args(p):
    """把 V5A4 推論參數加到 argparse；預設全是中性值（= V5A3）。"""
    g = p.add_argument_group("V5A4 推論（預設 = V5A3）")
    g.add_argument("--temps", type=float, nargs="+", help="各軌溫度：1 個值 = 四軌相同，或 4 個值（旋律 低音 和聲 力度）；預設 0.2")
    g.add_argument("--s-c-mel", type=float, default=1.0, help="旋律的和弦引導 s_c^mel（式 50）；< 1 = 旋律少聽和弦")
    g.add_argument("--s-c-acc", type=float, default=1.0, help="伴奏的和弦引導（設計稿固定 1）")
    g.add_argument("--s-h", type=float, default=1.0, help="哼唱引導 s_h（式 45）")
    g.add_argument("--kappa0", type=float, default=0.0, help="草稿權重 κ0（式 43）")
    g.add_argument("--kappa1", type=float, default=0.0, help="草稿是和弦音、HOLD 或 REST 時再加的 κ1（式 51）")
    g.add_argument("--lam", type=float, default=0.0, help="用模型重排移調的權重 λ（式 41）；0 = 只用規則")
    g.add_argument("--k-prior", type=Path, help="移調先驗 JSON（src/diag_v5a4.py --build-prior 產生）；不給 = 均勻")
    return g


def decode_cfg(a, temperature=None, rounds=None, k_weights=None):
    temps = a.temps or [temperature if temperature is not None else 0.2]
    if len(temps) not in (1, 4):
        sys.exit("--temps 要給 1 個或 4 個值")
    prior = None
    if getattr(a, "k_prior", None):
        import json
        prior = np.array(json.loads(Path(a.k_prior).read_text())["log_prior"])
    return DecodeCfg(temps=tuple(temps * 4 if len(temps) == 1 else temps), s_c=(a.s_c_mel, a.s_c_acc, a.s_c_acc, a.s_c_acc),
                     s_h=a.s_h, kappa0=a.kappa0, kappa1=a.kappa1, lam=a.lam, k_prior=prior,
                     k_weights=tuple(k_weights) if k_weights is not None else HD.W_ALIGNED,
                     rounds=rounds if rounds is not None else getattr(a, "rounds", 10))


def _tones_table(device):
    if HD._TABLE is None:
        HD._TABLE = HD._chord_table()
    return torch.as_tensor(HD._TABLE, device=device)


@torch.no_grad()
def rerank_k(model, b, cfg, chord_on, hum_on):
    """式 (40)、(41)：每筆重選整段移調。回傳 (新的 draft (B, T·K), k* (B,))。
    d0 = draft − k（pack_hum 的 base_draft）；p_θ 是照抄之前的旋律分佈，和 k 無關，所以所有 k 共用一次 forward。"""
    x, mask, chord, hum, draft, k = (b[n] for n in ("x", "mask", "chord", "hum", "draft", "k"))
    K, dev = model.hum_k, x.device
    lp_on = None
    if cfg.lam:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            cc = model.components(x, mask, chord, hum, draft, chord_on, hum_on)
        lp = cc["logits"][MEL].float().log_softmax(-1)[..., :HOLD]
        lp_on = (lp - lp.logsumexp(-1, keepdim=True)).cpu().numpy()                  # log p_θ(v | 起音)
    draft, ks = draft.clone(), k.clone()
    w = np.asarray(cfg.k_weights)
    for i in range(len(x)):
        n = int(mask[i].sum())
        lo, J = int(mask[i].int().argmax()), n * K
        d = draft[i, :J].cpu().numpy()
        if not hum_on[i] or not (d >= 0).any():
            continue
        d0 = np.where(d >= 0, d - int(k[i]), -1)
        ch = chord[i].cpu().numpy() if chord_on[i] else np.zeros_like(chord[i].cpu().numpy())
        S = HD.features(d0, x[i, :, MEL].cpu().numpy(), lo, lo + n, ch, K) @ w
        if cfg.k_prior is not None:
            S = S + cfg.k_prior
        if cfg.lam:
            q = HD.quantize_draft(d0, hum[i, :J, 2].cpu().numpy() > 0, n, K)
            V = np.flatnonzero(q < HOLD)
            if len(V):
                P = q[V][None] + HD.KS[:, None]
                ok = (P >= 0) & (P < HOLD)
                val = lp_on[i, lo + V][np.arange(len(V))[None], P.clip(0, HOLD - 1)]
                S = S + cfg.lam * np.where(ok, val, -30.0).mean(1)
        kb = int(HD.KS[int(np.argmax(S))])
        draft[i, :J] = torch.as_tensor(HD.apply_k(d0, kb), device=dev)
        ks[i] = kb
    return draft, ks


def hum_draft_tokens(b, K, hum_on):
    """式 (43) 的 q_t：已移調的哼唱量化到拍子上，(B, T) 旋律 token；遮罩外與沒有哼唱的樣本是 −1。"""
    mask, hum, draft = b["mask"], b["hum"], b["draft"]
    q = torch.full(mask.shape, -1, dtype=torch.long, device=mask.device)
    for i in range(len(mask)):
        n = int(mask[i].sum())
        d = draft[i, :n * K].cpu().numpy()
        if hum_on[i] and (d >= 0).any():
            q[i, mask[i]] = torch.as_tensor(HD.quantize_draft(d, hum[i, :n * K, 2].cpu().numpy() > 0, n, K), device=mask.device)
    return q


def _sample_cells_v5a4(logits, prev, prev_known, temps, gen):
    """_sample_cells 的各軌溫度版；四軌溫度相同時和 _sample_cells 逐位元相同。"""
    out, conf = [], 0.0
    for k in (MEL, BASS, HARM):
        lg = logits[k].float()
        conf = conf + lg.log_softmax(-1).max(-1).values
        lg = lg / temps[k]
        if k != HARM:
            lg[:, HOLD] = torch.where(prev_known & (prev[:, k] == REST), -torch.inf, lg[:, HOLD])
        out.append(torch.multinomial(lg.softmax(-1), 1, generator=gen).squeeze(1))
    onset = (out[0] < HOLD) | (out[1] < HOLD) | (out[2] != NO_HARM)
    lg = logits[VEL].float()
    conf = conf + lg.log_softmax(-1).max(-1).values
    lg = lg / temps[VEL]
    lg[:, NO_VEL] = torch.where(onset, -torch.inf, lg[:, NO_VEL])
    v = torch.multinomial(lg.softmax(-1), 1, generator=gen).squeeze(1)
    return torch.stack([*out, torch.where(onset, v, NO_VEL)], -1), conf


@torch.no_grad()
def infill_v5a4(model, batch, cfg=None, chord_on=True, hum_on=True, gen=None, return_k=False):
    """V5A4 的補全，回傳 (B, T, 4)（return_k=True 時另回傳最後用的 k* (B,)）。batch 要有 x、mask、chord、hum、draft、k。"""
    cfg = cfg or DecodeCfg()
    model.eval()
    b = dict(batch)
    x, mask, chord, hum = (b[k] for k in ("x", "mask", "chord", "hum"))
    dev, B = x.device, len(x)
    flag = lambda v: torch.full((B,), v, dtype=torch.bool, device=dev) if isinstance(v, bool) else v
    chord_on, hum_on = flag(chord_on), flag(hum_on)
    off = torch.zeros(B, dtype=torch.bool, device=dev)
    ks = b.get("k")
    if model.copy is not None and cfg.rerank():
        b["draft"], ks = rerank_k(model, b, cfg, chord_on, hum_on)
    draft = b["draft"]
    q = hum_draft_tokens(b, model.hum_k, hum_on) if cfg.draft_mix() else None
    table = _tones_table(dev) if q is not None else None
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")

    def dists(seq, sel):
        with torch.autocast(**amp):
            cc = model.components(seq, mask, chord, hum, draft, chord_on, hum_on, select=sel)
            cn = model.components(seq, mask, chord, hum, draft, off, hum_on, select=sel) if cfg.guided() else None
            c0 = model.components(seq, mask, chord, hum, draft, off, off, select=sel) if cfg.s_h != 1 else None
        out = []
        for k in range(4):
            if cn is None:
                out.append(cc["logits"][k])                                    # 中性：和 V5A3 相同的 logits
                continue
            a, n = (c["logits"][k].float().log_softmax(-1) for c in (cc, cn))
            base = n if c0 is None else c0["logits"][k].float().log_softmax(-1) * (1 - cfg.s_h) + cfg.s_h * n
            out.append((base + cfg.s_c[k] * (a - n)).log_softmax(-1))
        if model.copy is not None:                                               # 式 (25)
            out[MEL] = PitchCopy.mix(out[MEL].float().log_softmax(-1), cc["log_pcopy"], cc["z"], cc["has"])
        if q is not None:                                                        # 式 (43)、(51)
            qs = q[sel]
            ok = qs >= 0
            if ok.any():
                cs = chord[sel]
                on_c = chord_on[:, None].expand_as(mask)[sel]
                pitch = qs < HOLD
                tone = table[cs[:, 1].clamp(min=0), (qs.clamp(min=0) - cs[:, 0]) % 12] & pitch & on_c & (cs[:, 1] > 0)
                bonus = cfg.kappa0 + cfg.kappa1 * (tone | ~pitch).float()
                mel = out[MEL].float().clone()
                idx = ok.nonzero(as_tuple=True)[0]
                mel[idx, qs[idx]] += bonus[idx]
                out[MEL] = mel.log_softmax(-1)
        return out

    seq, total = x.clone(), mask.sum(1)
    todo = mask.clone()
    rounds = max(1, cfg.rounds)
    for r in range(1, rounds + 1):
        if not todo.any():
            break
        bi, t = todo.nonzero(as_tuple=True)
        tok, conf = _sample_cells_v5a4(dists(seq, todo), seq[bi, t - 1], ~todo[bi, t - 1], cfg.temps, gen)
        remain = (total * math.cos(math.pi * r / (2 * rounds))).ceil().long() if r < rounds else torch.zeros_like(total)
        n_fix = (todo.sum(1) - remain).clamp(min=1)
        score = torch.full(mask.shape, -torch.inf, device=dev)
        score[bi, t] = conf.float()
        fix = todo & (score.argsort(1, descending=True).argsort(1) < n_fix[:, None])
        keep = fix[bi, t]
        seq[bi[keep], t[keep]] = tok[keep]
        todo &= ~fix
    for k in (MEL, BASS):
        col = seq[..., k]
        for j in range(1, col.size(1)):
            col[mask[:, j] & (col[:, j] == HOLD) & (col[:, j - 1] == REST), j] = REST
    return (seq, ks) if return_k else seq


# ---------------------------------------------------------------- token -> 音符

def line_notes(col, vel):
    """單音聲部 -> [(起始格, 長度, pitch, velocity)]"""
    notes, cur = [], None
    for t, tok in enumerate(list(col) + [REST]):
        if tok == HOLD:
            continue
        if cur is not None:
            notes.append((cur[0], t - cur[0], cur[1], cur[2]))
        cur = (t, int(tok), _vel(vel, t)) if tok < HOLD else None
    return notes


def harm_notes(col, vel):
    onsets = [t for t, h in enumerate(col) if h != NO_HARM]
    notes = []
    for i, t in enumerate(onsets):
        end = min(onsets[i + 1] if i + 1 < len(onsets) else len(col), t + HARM_MAX_LEN)
        for pc in range(12):
            if col[t] >> pc & 1:
                notes.append((t, end - t, HARM_LOW + (pc - HARM_LOW) % 12, _vel(vel, t)))
    return notes


def _vel(vel, t):
    return int(vel_center(vel[t])) if t < len(vel) and vel[t] < NO_VEL else 80


def parts_of(seq, with_acc=True):
    """(T, 4) token -> [(名稱, notes, 音量比例)]"""
    seq = np.asarray(seq)
    v = seq[:, VEL]
    parts = [("MELODY", line_notes(seq[:, MEL], v), 1.0)]
    if with_acc:
        parts += [("BASS", line_notes(seq[:, BASS], v), 0.7), ("HARM", harm_notes(seq[:, HARM], v), 0.45)]
    return parts


# ---------------------------------------------------------------- 輸出

def write_midi(path, parts, bpm):
    mid = mido.MidiFile(ticks_per_beat=480)
    tick = 480 // STEPS_PER_BEAT
    for ch, (name, notes, scale) in enumerate(parts):
        track = mid.add_track(name)
        if ch == 0:
            track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
        events = []
        for start, length, pitch, vel in notes:
            v = max(1, min(127, int(vel * scale)))
            events += [((start + length) * tick, 0, pitch), (start * tick, v, pitch)]
        now = 0
        for when, v, pitch in sorted(events):
            track.append(mido.Message("note_on", channel=ch, note=pitch, velocity=v, time=when - now))
            now = when
    mid.save(path)


def render(parts, bpm, n_steps):
    """加法合成（衰減泛音，像電鋼琴），回傳 float32 音訊。"""
    step = 60 / bpm / STEPS_PER_BEAT
    audio = np.zeros(int((n_steps * step + 1.0) * SR))
    for _, notes, scale in parts:
        for start, length, pitch, vel in notes:
            t = np.arange(int((length * step + 0.15) * SR)) / SR
            freq = 440 * 2 ** ((pitch - 69) / 12)
            tone = sum(0.5 ** h * np.sin(2 * np.pi * freq * (h + 1) * t) * np.exp(-(1.5 + h) * t)
                       for h in range(5) if freq * (h + 1) < SR / 2)
            tone *= np.minimum(t / 0.005, 1) * np.clip((t[-1] - t) / 0.15, 0, 1)
            s = int(start * step * SR)
            audio[s:s + len(t)] += tone * vel / 127 * scale
    return audio.astype(np.float32)


def write_wav(path, audio):
    audio = audio * 0.9 / max(np.abs(audio).max(), 1e-9)
    wavfile.write(path, SR, (audio * 32767).astype(np.int16))


def _selftest(run, n=48):
    """中性設定時 infill_v5a4 和 infill 逐位元相同；各個新開關確實會改變輸出。"""
    from Models.hum_chord_transformer_v5a4 import load_model
    from dataloader.POPloader_v5a4 import POP909FreeHum
    from dataloader.hum_degrade_v5a4 import load_theta
    from dataloader.hum_data_v5a4 import ErrorBank, load_records
    from dataclasses import replace
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(run, dev)
    ds = POP909FreeHum("val", K=model.hum_k, cond="free:0.5", max_stretch=1.25, sigma=1.0, theta=load_theta(ROOT / "runs/hum_fit_v3/fit.json"),
                       bank=ErrorBank(load_records("TRAIN")), bank_p=1.0, limit=n, dataset=ck.get("dataset", "pop909"),
                       chord_path=ck.get("chord_path", "bar"))
    batch = {k: v.to(dev) for k, v in next(iter(torch.utils.data.DataLoader(ds, n))).items()}
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'✓' if cond else '✗'} {name}")

    g = lambda: torch.Generator(dev).manual_seed(0)
    ref = infill(model, batch, True, True, 0.2, g(), 10)
    check("中性設定：infill_v5a4 = infill（V5A3）", torch.equal(ref, infill_v5a4(model, batch, DecodeCfg(), gen=g())))
    check("中性設定、關掉和弦：仍相同", torch.equal(infill(model, batch, False, True, 0.2, g(), 10),
                                             infill_v5a4(model, batch, DecodeCfg(), chord_on=False, gen=g())))
    cfg = DecodeCfg(s_c=(1.0 + 1e-9, 1, 1, 1))
    same = (infill_v5a4(model, batch, cfg, gen=g()) == ref).float().mean().item()
    check(f"引導路徑在 s_c ≈ 1 時和中性幾乎相同（逐格一致 {same:.1%}）", same > 0.97)
    mk = batch["mask"]
    for tag, c in (("旋律少聽和弦 s_c^mel = 0", DecodeCfg(s_c=(0.0, 1, 1, 1))), ("草稿 κ0 = 3", DecodeCfg(kappa0=3.0)),
                   ("重排移調 λ = 1", DecodeCfg(lam=1.0)), ("s_h = 1.5", DecodeCfg(s_h=1.5))):
        out = infill_v5a4(model, batch, c, gen=g())
        ch = (out[..., MEL] != ref[..., MEL])[mk].float().mean().item()
        acc_same = torch.equal(out[mk][:, 1:], ref[mk][:, 1:]) if tag.startswith("旋律") else None
        check(f"{tag}：旋律有 {ch:.1%} 的格不同" + ("" if acc_same is None else "（伴奏也會因已填的旋律而變）"), ch > 0)
    big = infill_v5a4(model, batch, DecodeCfg(kappa0=30.0), gen=g())
    q = hum_draft_tokens(batch, model.hum_k, torch.ones(n, dtype=torch.bool, device=dev))
    has = mk & (q >= 0)
    hit = (big[..., MEL][has] == q[has]).float().mean().item()
    check(f"κ0 很大時旋律幾乎等於哼唱草稿（{hit:.1%}）", hit > 0.95)
    _, k1 = infill_v5a4(model, batch, DecodeCfg(lam=0.0, k_prior=np.zeros(len(HD.KS))), gen=g(), return_k=True)
    check("均勻先驗、λ = 0 的重排 = 規則選的 k*", torch.equal(k1, batch["k"]))
    print("全部通過" if ok else "有項目沒通過")
    return ok


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--selftest":
        sys.exit(0 if _selftest(sys.argv[2]) else 1)
