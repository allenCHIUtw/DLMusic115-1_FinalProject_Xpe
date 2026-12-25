"""Anticipatory Music Transformer（arXiv 2306.08620）官方權重，補同一組測試段落的旋律。
提示與取樣照官方 anticipation/sample.py 的 generate()；序列不到 1017 個標記，不會移動視窗，所以能用 KV cache 整批跑，結果和官方逐步重算相同。

輸入：只有旋律軌（鋼琴音色），前後各 6 小節。取樣：top-p 0.95（論文人評的設定）、溫度 1.0。只允許補鋼琴音色（不然它會另外配器）。
注意：權重的 scale_attn_by_inverse_layer_idx=True，transformers 的 sdpa 路徑會默默忽略它，模型會變差。load() 把這個縮放先乘進 query 的權重，結果等價、又能用 sdpa 加速。
時間：100 BPM，一格 16 分音符 = 150 ms = 15 個時間單位。

    ~/.venvs/strict/bin/python gen_amt.py --model <music-medium-800k 資料夾>
    ~/.venvs/strict/bin/python gen_amt.py --model … --name amt_ft --finetune 3        用和我們相同的訓練歌曲微調過的版本
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

import common as C

DUR, NOTE, REST, CTRL, SPECIAL, ANTICIPATE = 10000, 11000, 27512, 27513, 55025, 55027
U, DELTA, SEC = 15, 500, 100                                               # 一格、預告 5 秒、1 秒


def load(path, dtype):
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, attn_implementation="sdpa")
    assert m.config.scale_attn_by_inverse_layer_idx and not m.config.reorder_and_upcast_attn
    with torch.no_grad():
        for i, b in enumerate(m.transformer.h):                            # c_attn 的前 1/3 是 query
            b.attn.c_attn.weight[:, :m.config.n_embd] /= i + 1
            b.attn.c_attn.bias[:m.config.n_embd] /= i + 1
    m.config.scale_attn_by_inverse_layer_idx = False
    return m.to("cuda").eval()


def events(ns, at=0):
    return [((a + at) * U, DUR + min(d * U, 999), NOTE + p) for a, d, p in ns]


def pad(ev, end, prev=0):
    """官方 ops.pad：超過 1 秒沒有事件就補 REST"""
    out = []
    for t, d, n in [*ev, (end, None, None)]:
        while t > prev + SEC:
            prev += SEC
            out.append((prev, DUR, REST))
        if d is not None:
            out.append((t, d, n))
            prev = t
    return out


def prompt(mel):
    """-> (已交錯的提示事件, 還沒輪到的後文, 目前時間)。官方 ops.anticipate + generate() 開頭"""
    past = pad(events(C.notes(mel[:C.LO])), C.LO * U)
    fut = events(C.notes(mel[C.HI:]), C.HI)
    out, now = [], 0
    for e in past:
        while fut and now >= fut[0][0] - DELTA:
            out.append(tuple(CTRL + v for v in fut.pop(0)))
        out.append(e)
        now = e[0]
    return out, fut, now


def example(x, rng=None):
    """整段旋律 -> (標記, 要學的位置)：提示 + 真的挖空內容（後文照樣提前預告）+ 一個落在挖空範圍之後的時間 = 結束"""
    mel = x[:, 0]
    ev, fut, now = prompt(mel)
    o = min(e[0] if e[0] < CTRL else e[0] - CTRL for e in ev)
    t, y = [ANTICIPATE] + [v for a, d, n in ev for v in (a - o, d, n)], []
    for a, d, n in pad(events(C.notes(mel[C.LO:C.HI]), C.LO), C.HI * U, now) + [(C.HI * U, None, None)]:
        while fut and now >= fut[0][0] - DELTA:
            p, q, r = fut.pop(0)
            t += [CTRL + p - o, CTRL + q, CTRL + r]
        y += range(len(t), len(t) + (1 if d is None else 3))
        t += [a - o] if d is None else [a - o, d, n]
        now = a
    return t, y


def make_loss(model):
    def loss(B):
        n = max(len(t) for t, _ in B)
        x = torch.tensor([t + [0] * (n - len(t)) for t, _ in B], device=model.device)
        at = torch.tensor([(i, j) for i, (_, y) in enumerate(B) for j in y], device=model.device)
        h = model.transformer(x, use_cache=False).last_hidden_state[at[:, 0], at[:, 1] - 1]
        return torch.nn.functional.cross_entropy(model.lm_head(h).float(), x[at[:, 0], at[:, 1]], reduction="sum"), len(at)
    return loss


@torch.no_grad()
def generate(model, mels, top_p, gen, temp=1.0, max_events=200):
    dev, B = model.device, len(mels)
    off, queue, fut, now, new = [], [], [], [], [[] for _ in mels]
    for m in mels:
        ev, f, t = prompt(m)
        o = min(e[0] if e[0] < CTRL else e[0] - CTRL for e in ev)              # 官方：時間相對於視窗內最早的事件
        off.append(o); fut.append(f); now.append(t)
        queue.append([ANTICIPATE] + [v for a, d, n in ev for v in (a - o, d, n)])

    def feed(i):
        """取樣前先放進該預告的後文"""
        while fut[i] and now[i] >= fut[i][0][0] - DELTA:
            t, d, n = fut[i].pop(0)
            queue[i] += [CTRL + t - off[i], CTRL + d, CTRL + n]

    for i in range(B):
        feed(i)
    end, lo, done, part, over = C.HI * U, C.LO * U, np.zeros(B, bool), [[] for _ in mels], 0
    k = min(map(len, queue))
    x, cache = torch.tensor([q[:k] for q in queue], device=dev), None
    queue = [q[k:] for q in queue]
    ids = torch.arange(55028, device=dev)
    is_time, is_dur, is_note = ids < DUR, (ids >= DUR) & (ids < NOTE), ((ids >= NOTE) & (ids < NOTE + 128)) | (ids == REST)
    live = list(range(B))                                                  # 還在跑的序列；補完的就移出批次，省記憶體
    while live:
        o = model.transformer(x, past_key_values=cache, use_cache=True)
        cache, need, pick = o.past_key_values, [i for i in live if not done[i] and not queue[i]], {}
        if need:
            lg = model.lm_head(o.last_hidden_state[[live.index(i) for i in need], -1]).float()
            slot = torch.tensor([len(part[i]) for i in need], device=dev)[:, None]
            early = torch.tensor([max(lo, now[i]) - off[i] for i in need], device=dev)[:, None]
            ok = torch.where(slot == 0, is_time & (ids >= early), torch.where(slot == 1, is_dur, is_note))
            pr, ix = (lg / temp).masked_fill(~ok, -torch.inf).softmax(-1).topk(4000, -1)
            cum = pr.cumsum(-1)
            assert (cum[:, -1] >= top_p).all(), "top-p 需要更多候選"
            pr[(cum - pr) > top_p] = 0
            pick = dict(zip(need, ix.gather(1, torch.multinomial(pr, 1, generator=gen))[:, 0].tolist()))
        nxt = [0] * B
        for i in live:
            if done[i]:
                continue
            if queue[i]:
                nxt[i] = queue[i].pop(0)
                continue
            nxt[i] = pick[i]
            part[i].append(pick[i])
            if len(part[i]) == 1 and part[i][0] + off[i] >= end:               # 下一個音已在挖空範圍之後 = 補完
                done[i] = True
            elif len(part[i]) == 3:
                t, d, n = part[i]
                part[i] = []
                now[i] = t + off[i]
                new[i].append((now[i], d - DUR, n - NOTE))
                feed(i)
                if len(new[i]) >= max_events:
                    done[i], over = True, over + 1
        if done[live].mean() > 0.5:
            keep = [r for r, i in enumerate(live) if not done[i]]
            live, cache = [live[r] for r in keep], tuple(tuple(t[keep] for t in kv) for kv in cache)
        x = torch.tensor([nxt[i] for i in live], device=dev)[:, None]
    return [[((t - lo) / U, d / U, p) for t, d, p in ev if p < 128] for ev in new], over


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--name", default="amt_medium")
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--limit", type=int)
    p.add_argument("--finetune", type=int, default=0, metavar="EPOCHS", help="先用和 v5a3 相同的訓練歌曲微調，再生成")
    p.add_argument("--lr", type=float, default=3e-5)
    a = p.parse_args()
    model = load(a.model, torch.float32 if a.finetune else torch.float16)
    if a.finetune:
        model = C.finetune(model, example, make_loss(model), a.lr, 16, a.finetune).half()
    _, X, _ = C.testset()
    M = X[:a.limit, :, 0]
    order = np.argsort([len(prompt(m)[0]) for m in M])
    for seed in a.seeds:
        g, G, over = torch.Generator("cuda").manual_seed(seed), [None] * len(M), 0
        for s in range(0, len(M), a.bs):
            ix = order[s:s + a.bs]
            out, o = generate(model, M[ix], a.top_p, g, a.temperature)
            over += o
            for i, ns in zip(ix, out):
                G[i] = C.to_gap(ns)
        if a.limit is None:
            C.save(a.name, seed, np.stack(G))
        else:
            for i in range(3):
                print("答案", C.notes(M[i][C.LO:C.HI]), "\n生成", C.notes(G[i]))
        print("超過事件上限的段數", over, flush=True)


if __name__ == "__main__":
    main()
