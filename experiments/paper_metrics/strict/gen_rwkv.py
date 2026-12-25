"""MIDI-RWKV（arXiv 2506.13001）官方權重，補同一組測試段落的旋律。推論用這裡的批次 PyTorch 版 RWKV-7；提示格式與取樣照官方 rwkv.cpp/python。

輸入：只有旋律軌（官方在 POP909 上也只用旋律軌）。取樣：溫度 1.0、重複懲罰 1.2、top-k 20、top-p 0.95、epsilon 9e-4（官方設定）。
控制標記（每小節的音數、同時發聲數、音長種類）官方是從「答案」算出來的，等於多給提示。這裡分三種：
    gt    官方做法，從答案算        ctx   從前 4 小節算，不看答案        none  不給
前後文：--ctx-bars 6 = 和其他模型相同；16 = 官方的 C = 4N

    ~/.venvs/strict/bin/python gen_rwkv.py --repo <MIDI-RWKV> --hint ctx --ctx-bars 6
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from miditok import MMM, TokSequence
from symusic import Note, Score, Tempo, TimeSignature, Track

import common as C

TPQ, STEP = 480, 120                                                       # 一格 16 分音符 = 120 tick
BANNED = [0, 4, 6, 7, 8, 663, 797]                                         # 官方 StopLogitsProcessor 擋掉的標記


class RWKV7:
    """逐 token、整批前進。state：兩個 token shift (L, B, C) 與 (L, B, H, 64, 64)"""

    def __init__(self, path, dev):
        w = {k: v.float().to(dev).squeeze() for k, v in torch.load(path, map_location="cpu", weights_only=True).items()}
        self.w, self.dev, self.L = w, dev, 1 + max(int(k.split(".")[1]) for k in w if k.startswith("blocks."))
        self.C, self.N = w["emb.weight"].shape[1], 64
        self.H = self.C // self.N

    def init(self, B):
        z = lambda *s: torch.zeros(self.L, B, *s, device=self.dev)
        return [z(self.C), z(self.C), z(self.H, self.N, self.N)]

    def ln(self, x, k):
        return F.layer_norm(x, (self.C,), self.w[k + ".weight"], self.w[k + ".bias"])

    def step(self, tok, state):
        w, B, H, N = self.w, len(tok), self.H, self.N
        x, v0 = self.ln(w["emb.weight"][tok], "blocks.0.ln0"), None
        for i in range(self.L):
            p = f"blocks.{i}.att."
            q = lambda n: w[p + n]
            y = self.ln(x, f"blocks.{i}.ln1")
            d = state[0][i] - y
            state[0][i] = y
            mix = lambda n: y + d * q("x_" + n)
            r, k, v = (mix(a) @ q(n + ".weight").T for a, n in (("r", "receptance"), ("k", "key"), ("v", "value")))
            dec = torch.exp(-torch.exp(-F.softplus(-(q("w0") + torch.tanh(mix("w") @ q("w1")) @ q("w2"))) - 0.5))
            if i == 0:
                v0 = v
            else:
                v = v + (v0 - v) * torch.sigmoid(q("v0") + mix("v") @ q("v1") @ q("v2"))
            a = torch.sigmoid(q("a0") + mix("a") @ q("a1") @ q("a2"))
            g = torch.sigmoid(mix("g") @ q("g1")) @ q("g2")
            kk = F.normalize((k * q("k_k")).view(B, H, N), dim=-1)
            k = (k * (1 + (a - 1) * q("k_a"))).view(B, H, N)
            r, v = r.view(B, H, N), v.view(B, H, N)
            S = state[2][i]                                                # (B, H, v 維, k 維)
            S = S * dec.view(B, H, 1, N) - (S @ kk[..., None]) * (kk * a.view(B, H, N))[..., None, :] + v[..., None] * k[..., None, :]
            state[2][i] = S
            o = F.group_norm((S @ r[..., None]).reshape(B, -1), H, q("ln_x.weight"), q("ln_x.bias"), eps=64e-5)
            o = o + ((r * k * q("r_k")).sum(-1, keepdim=True) * v).reshape(B, -1)
            x = x + (o * g) @ q("output.weight").T
            y = self.ln(x, f"blocks.{i}.ln2")
            k = y + (state[1][i] - y) * w[f"blocks.{i}.ffn.x_k"]
            state[1][i] = y
            x = x + torch.relu(k @ w[f"blocks.{i}.ffn.key.weight"].T) ** 2 @ w[f"blocks.{i}.ffn.value.weight"].T
        return self.ln(x, "ln_out") @ w["head.weight"].T


def bar_tokens(tok, ns, n_bars):
    """[(格, 長度, 音高)] -> 每小節的基本標記（還沒做 BPE），長度 n_bars。空小節 = 只有 Bar、TimeSig。"""
    s = Score(TPQ)
    s.tempos.append(Tempo(0, 100)); s.time_signatures.append(TimeSignature(0, 4, 4))
    t = Track("MELODY", 0, False)
    for a, d, p in ns:
        t.notes.append(Note(a * STEP, d * STEP, p, 80))
    s.tracks.append(t)
    q = tok.encode(s, concatenate_track_sequences=False)[0]
    tok.decode_token_ids(q)
    bars, head = [], []
    for x in q.tokens:
        if x == "Bar_None":
            bars.append([])
        (bars[-1] if bars else head).append(x)
    bars[-1] = [x for x in bars[-1] if x != "Track_End"]
    assert head == ["Track_Start", "Program_0"] and len(bars) <= n_bars, (head, len(bars))
    return bars + [["Bar_None", "TimeSig_4/4"]] * (n_bars - len(bars))


def controls(ns, bar):
    """一小節的 8 個控制標記，順序與門檻照官方 generate.py（MidiTok 的 BarOnsetPolyphony、BarNoteDensity、BarNoteDuration）"""
    here = [d for a, d, _ in ns if a // C.BAR == bar]
    has = lambda f: int(any(f(d) for d in here))
    return ["ACBarOnsetPolyphonyMin_1", "ACBarOnsetPolyphonyMax_1", f"ACBarNoteDensity_{len(here) if len(here) < 18 else '18+'}",
            *(f"ACBarNoteDuration{n}_{has(lambda d, k=k: d == k)}" for n, k in (("Whole", 16), ("Half", 8), ("Quarter", 4), ("Eight", 2), ("Sixteenth", 1)))]


def encode(tok, tokens):
    s = TokSequence(tokens=list(tokens), ids=[tok.vocab[t] for t in tokens], are_ids_encoded=False)
    tok.encode_token_ids(s)
    return list(s.ids)


@torch.no_grad()
def generate(model, prompts, acs, n_bars, table, gen, temp=1.0, max_new=600):
    """prompts：已編碼的提示；acs：每段每小節的控制標記 id（可為 None）。回傳每段生成的 id。"""
    dev, B = model.dev, len(prompts)
    queue, out = [list(p) for p in prompts], [[] for _ in prompts]
    seen = torch.zeros(B, len(table), dtype=torch.bool, device=dev)
    for i, p in enumerate(prompts):
        seen[i, torch.tensor(p, device=dev)] = True
    bars, done, state, new = np.zeros(B, int), np.zeros(B, bool), model.init(B), np.zeros(B, int)
    lg = None
    while not done.all():
        tok = np.zeros(B, np.int64)
        need = np.array([not q and not e for q, e in zip(queue, done)])
        if need.any():
            s = lg.clone()
            s[:, BANNED] = -999999.0
            s = s / temp                                                   # 官方順序：禁用標記 -> 溫度 -> 重複懲罰 -> epsilon -> top-k -> top-p
            s = torch.where(seen, s / 1.2, s)
            s[s.softmax(-1) < 9e-4] = -torch.inf
            v, ix = s.topk(20, -1)
            pr = v.softmax(-1)
            pr[(pr.cumsum(-1) - pr) > 0.95] = 0
            pick = ix.gather(1, torch.multinomial(pr, 1, generator=gen))[:, 0].cpu().numpy()
        for i in range(B):
            if done[i]:
                continue
            if queue[i]:
                tok[i] = queue[i].pop(0)
                continue
            t = int(pick[i])
            nb = table[t]
            bars[i] += nb
            new[i] += 1
            if bars[i] >= n_bars or new[i] > max_new:                      # 第 n+1 小節開始 = 補完
                done[i] = True
                continue
            out[i].append(t)
            seen[i, t] = True
            tok[i] = t
            if nb and acs is not None:
                queue[i] = list(acs[i][bars[i]])
                out[i] += queue[i]
        lg = model.step(torch.from_numpy(tok).to(dev), state)
    return out, new


def decode(tok, ids, n_bars):
    """生成的標記 -> [(格, 長度, 音高)]，時間以挖空處開頭為 0。第一小節的 Bar 在提示裡。"""
    s = TokSequence(ids=list(ids), are_ids_encoded=True)
    tok.decode_token_ids(s)
    ns, bar, pos, pitch = [], 0, 0, None
    for t in tok._ids_to_tokens(s.ids):
        k, _, v = t.partition("_")
        if k == "Bar":
            bar, pos = bar + 1, 0
        elif k == "Position":
            pos = int(v) / 3
        elif k == "Pitch":
            pitch = int(v)
        elif k == "Duration" and pitch is not None:
            b, q, r = map(int, v.split("."))
            ns.append((bar * C.BAR + pos, (b + q / r) * 4, pitch))
            pitch = None
    return ns


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--hint", choices=("gt", "ctx", "none"), required=True)
    p.add_argument("--ctx-bars", type=int, default=6)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    tok = MMM(params=a.repo / "train/tokenizer/tokenizer_with_acs.json")
    model = RWKV7(a.repo / "midi_rwkv.pth", "cuda")
    W, X, _ = C.testset()
    table = np.zeros(tok.vocab_size, int)                                  # 每個 BPE 標記含幾個 Bar
    for i in range(tok.vocab_size):
        s = TokSequence(ids=[i], are_ids_encoded=True)
        tok.decode_token_ids(s)
        table[i] = sum(j == tok.vocab["Bar_None"] for j in s.ids)
    prompts, acs, n = [], [], C.GAP * C.BAR
    for (_, _, seg, b), x in list(zip(W, X))[:a.limit]:
        lo = b + C.PAST
        l, r = min(a.ctx_bars, lo), min(a.ctx_bars, len(seg["tokens"]) - lo - C.GAP)
        past = C.notes(seg["tokens"][lo - l:lo, :, 0].reshape(-1))
        fut = C.notes(seg["tokens"][lo + C.GAP:lo + C.GAP + r, :, 0].reshape(-1))      # 從挖空處延續過來的音不給
        pb, fb = bar_tokens(tok, past, l), bar_tokens(tok, fut, r)
        while fb and len(fb[-1]) == 2:                                     # MidiTok 不會寫出結尾的空小節
            fb.pop()
        src = {"gt": C.notes(x[C.LO:C.HI, 0]), "ctx": C.notes(x[C.LO - n:C.LO, 0]), "none": None}[a.hint]
        ac = [controls(src, k) for k in range(C.GAP)] if src is not None else None
        prompts.append(encode(tok, ["Track_Start", "Program_0", *sum(pb, []), *["Infill_Bar"] * C.GAP, *sum(fb, []), "Track_End", "FillBar_Start",
                                    "Bar_None", "TimeSig_4/4", *(ac[0] if ac else [])]))
        acs.append([[tok.vocab[t] for t in q] for q in ac] if ac else None)
    print("提示長度中位", np.median([len(q) for q in prompts]), flush=True)
    name = f"rwkv_{a.hint}" + (f"_c{a.ctx_bars}" if a.ctx_bars != C.PAST else "") + (f"_t{a.temperature:.1f}".replace(".", "") if a.temperature != 1 else "")
    order = np.argsort([len(q) for q in prompts])
    for seed in a.seeds:
        g, G, cut = torch.Generator("cuda").manual_seed(seed), [None] * len(prompts), 0
        for s in range(0, len(order), a.bs):
            ix = order[s:s + a.bs]
            out, new = generate(model, [prompts[i] for i in ix], [acs[i] for i in ix] if acs[0] else None, C.GAP, table, g, a.temperature)
            cut += int((new > 600).sum())
            for i, o in zip(ix, out):
                G[i] = C.to_gap(decode(tok, o, C.GAP))
        if a.limit is None:
            C.save(name, seed, np.stack(G))
        else:
            for i in range(3):
                print("答案", C.notes(X[i][C.LO:C.HI, 0]), "\n生成", C.notes(G[i]))
        print("超過長度上限的段數", cut, flush=True)


if __name__ == "__main__":
    main()
