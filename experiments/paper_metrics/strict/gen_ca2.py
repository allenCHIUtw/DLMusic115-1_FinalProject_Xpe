"""Composer's Assistant 2（arXiv 2407.14700）官方權重（v2.1.0，MIT 授權），補同一組測試段落的旋律。不需要 REAPER。
輸入編碼照官方 encoding_functions.py 的 encode_midisongbymeasure_with_masks（duration 模式），字彙照 unjoined_vocab_tokenizer.py，取樣照論文與 nn_server.py。

輸入：只有旋律軌（鋼琴），16 小節一次給，挖空的 4 小節換成 mask；--acc 再加上前後文的伴奏。每拍 24 格，16 分音符 = 6 格。
取樣：溫度 1.0、top-p 0.85（論文設定）、top-k 50（transformers 預設，官方沒有改）、最短 2 個標記。mask 編號的順序與起點隨機（官方做法）。
論文評估時會把答案的節奏、音域當成控制標記給模型；這裡不給任何控制標記。

    ~/.venvs/strict/bin/python gen_ca2.py --model <放 config.json、pytorch_model.bin 的資料夾>
    ~/.venvs/strict/bin/python gen_ca2.py --model … --name ca2_ft --finetune 4        用和我們相同的訓練歌曲微調過的版本
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

import common as C

VOCAB = [";<unk>", ";<bos>", ";<eos>", ";<pad>", *(f";B:{x}" for x in range(8)), *(f";M:{x}" for x in range(8)), *(f";L:{x}" for x in range(1, 193)),
         *(f";I:{x}" for x in range(258)), *(f";R:{x}" for x in range(1, 64)), *(f";<extra_id_{x}>" for x in range(256)), ";<mono>", ";<poly>",
         *(f";<instruction_{x}>" for x in range(512)), *(f";N:{x}" for x in range(128)), *(f";d:{x}" for x in range(193)), *(f";D:{x}" for x in range(128)),
         *(f";w:{x}" for x in range(1, 193))]
ID, EOS, PAD, U = {v: i for i, v in enumerate(VOCAB)}, 2, 3, 6


def tail(ns, bar):
    """一小節的音符 -> ;w（往前走）;d（音長，有變才寫）;N（音高）"""
    out, click, dur = [], 0, None
    for a, d, p in ns:
        if a // C.BAR == bar:
            c, L = a % C.BAR * U, min(d * U, 192)
            if c != click:
                out.append(f";w:{c - click}")
                click = c
            if L != dur:
                out.append(f";d:{L}")
                dur = L
            out.append(f";N:{p}")
    return out


HEAD = ([";I:0"], [";I:0", ";R:1"], [";I:0", ";R:2"])                        # 旋律、和聲、低音：同一種樂器依平均音高由高到低排（官方規則）


def known(ns):
    """去掉挖空處的音（音落在挖空處才算；從前文延續進來的只留到挖空處為止）"""
    return [(a, min(d, C.LO - a) if a < C.LO else d, p) for a, d, p in ns if a < C.LO or a >= C.HI]


def encode(tracks, ids):
    """tracks：各聲部的 [(格, 長度, 音高)]；ids[聲部][k] = 挖空第 k 小節用的 mask 編號。
    音量 M：有音的小節和挖空處都給 5（外掛的預設），空小節給 0（官方算法）；100 BPM = B:3"""
    out, tracks = [], [known(t) for t in tracks]
    for b in range(C.T // C.BAR):
        gap = C.PAST <= b < C.PAST + C.GAP
        t = [tail(ns, b) for ns in tracks]
        out += [f";M:{5 if any(t) or gap else 0}", ";B:3", ";L:96"]
        for v, w in enumerate(t):
            out += [*HEAD[v], f";<extra_id_{ids[v][b - C.PAST]}>"] if gap else [*HEAD[v], *w] if w else []
    return [ID[x] for x in out]


def parts(x):
    """(256, 4) token -> 旋律、和聲、低音的音符（和聲用專案寫 MIDI 的同一套轉法）"""
    from src.generate_v5a3 import parts_of
    q = {k: sorted((a, d, p) for a, d, p, _ in ns) for k, ns, _ in parts_of(x)}
    return q["MELODY"], q["HARM"], q["BASS"]


def draw(rng, n):
    """n 個聲部 × 4 小節的 mask 編號：起點與順序隨機（官方做法）"""
    v = rng.integers(0, 256 - n * C.GAP + 1) + rng.permutation(n * C.GAP)
    return v.reshape(n, C.GAP).tolist()


def example(x, rng, acc=False):
    """整段旋律 -> (輸入, 答案)：答案依 mask 編號由小到大排，空小節只有 mask（官方 labels 的寫法）"""
    P = parts(x) if acc else [C.notes(x[:, 0])]
    ids = draw(rng, len(P))
    y = [w for n, v, b in sorted((n, v, b) for v, r in enumerate(ids) for b, n in enumerate(r)) for w in (f";<extra_id_{n}>", *tail(P[v], b + C.PAST))]
    return encode(P, ids), [ID[w] for w in y] + [EOS]


def fast_attention(model):
    """加伴奏的輸入很長，微調時 T5 的注意力改用 PyTorch 內建的省記憶體版本（同一條公式，不必存整張長度 × 長度的表）。
    省記憶體版不能對相對位置表算梯度，所以那張表（9.8 萬個參數，占 0.05%）固定不訓練。生成時有快取，仍走原本的寫法。
    激活函數 gelu_new 也換成等價的內建版（少存中間結果）。"""
    from transformers.models.t5.modeling_t5 import T5Attention
    old = T5Attention.forward

    def forward(self, hidden_states, mask=None, key_value_states=None, position_bias=None, past_key_value=None, layer_head_mask=None, query_length=None,
                use_cache=False, output_attentions=False, cache_position=None):
        if past_key_value is not None or use_cache or output_attentions or layer_head_mask is not None:
            return old(self, hidden_states, mask, key_value_states, position_bias, past_key_value, layer_head_mask, query_length, use_cache, output_attentions, cache_position)
        B, n = hidden_states.shape[:2]
        src = hidden_states if key_value_states is None else key_value_states
        q, k, v = (f(h).view(B, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2) for f, h in ((self.q, hidden_states), (self.k, src), (self.v, src)))
        if position_bias is None:
            m = k.shape[2]
            position_bias = self.compute_bias(n, m, device=q.device).detach() if self.has_relative_attention_bias else q.new_zeros(1, self.n_heads, n, m)
            if mask is not None:
                position_bias = position_bias + mask[..., :m]
            position_bias = position_bias.to(q.dtype).contiguous()          # 各層共用同一張；不連續的話會默默退回耗記憶體的版本
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=position_bias, dropout_p=self.dropout if self.training else 0.0, scale=1.0)
        return self.o(o.transpose(1, 2).reshape(B, n, self.inner_dim)), None, position_bias
    T5Attention.forward = forward
    for w in model.modules():
        if type(w).__name__ == "T5DenseGatedActDense":
            assert type(w.act).__name__ == "NewGELUActivation"
            w.act = torch.nn.GELU(approximate="tanh")


def make_loss(model):
    def loss(B):
        n, m = (-(-max(len(b[i]) for b in B) // 16) * 16 for i in (0, 1))   # 補到 16 的倍數，注意力表就不必每層另外複製
        x = torch.tensor([x + [PAD] * (n - len(x)) for x, _ in B], device=model.device)
        y = torch.tensor([y + [-100] * (m - len(y)) for _, y in B], device=model.device)
        g = model(input_ids=x, attention_mask=(x != PAD).long(), labels=y, use_cache=False).logits.float()
        return torch.nn.functional.cross_entropy(g.transpose(1, 2), y, ignore_index=-100, reduction="sum"), int((y != -100).sum())
    return loss


def decode(tok, ids):
    """-> [(格, 長度, 音高)]。官方寫回規則：沒寫音長時用半拍、超出該小節的音不寫"""
    ns, bar = [], None
    for t in tok:
        k = VOCAB[t][1:]
        if k.startswith("<extra_id_"):
            n = int(k[10:-1])
            bar, click, dur = (ids.index(n) if n in ids else None), 0, 12
        elif bar is not None and k[:2] in ("w:", "d:", "N:"):
            v = int(k[2:])
            if k[0] == "w":
                click += v
            elif k[0] == "d":
                dur = v
            elif click < C.BAR * U:
                ns.append((bar * C.BAR + click / U, dur / U, v))
    return ns


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--name", default="ca2")
    p.add_argument("--top-p", type=float, default=0.85)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--limit", type=int)
    p.add_argument("--acc", action="store_true", help="前後文再加上和聲與低音；挖空處三個聲部都要補（和 v5a2、v5a3 的 ctx 相同）")
    p.add_argument("--finetune", type=int, default=0, metavar="EPOCHS", help="先用和 v5a3 相同的訓練歌曲微調，再生成")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--train-bs", type=int, default=16)
    p.add_argument("--micro", type=int, default=4, help="微調時一次放幾筆進顯存")
    a = p.parse_args()
    assert len(VOCAB) == 1944
    model = T5ForConditionalGeneration.from_pretrained(a.model).to("cuda").eval()
    if a.finetune:
        if a.acc:
            fast_attention(model)
        model = C.finetune(model, lambda x, g: example(x, g, a.acc), make_loss(model), a.lr, a.train_bs, a.finetune, a.micro)
    model = model.to(torch.bfloat16)
    _, X, _ = C.testset()
    M = X[:a.limit, :, 0]
    for seed in a.seeds:
        torch.manual_seed(seed)
        t0 = time.time()
        rng, G, cut, poly = np.random.default_rng(seed), [None] * len(M), 0, []
        ids = [draw(rng, 3 if a.acc else 1) for _ in M]
        enc = [encode(parts(x) if a.acc else [C.notes(m)], k) for x, m, k in zip(X, M, ids)]
        print("輸入長度：中位", np.median([len(e) for e in enc]), "最長", max(len(e) for e in enc), "（官方上限 1650）", flush=True)
        order, s = np.argsort([len(e) for e in enc]), 0
        while s < len(M):
            ix = order[s:s + a.bs]
            while len(ix) > 1 and len(ix) * len(enc[ix[-1]]) > a.bs * 700:                # 解碼器的快取隨總標記數成長
                ix = ix[:-1]
            s += len(ix)
            n = max(len(enc[i]) for i in ix)
            x = torch.tensor([enc[i] + [PAD] * (n - len(enc[i])) for i in ix], device="cuda")
            with torch.no_grad():                                                         # 編碼器的注意力隨長度平方成長：分小批算；解碼器整批一起走
                h = torch.cat([model.encoder(input_ids=v, attention_mask=(v != PAD).long()).last_hidden_state for v in x.split(max(1, 64 * 400 ** 2 // n ** 2))])
                y = model.generate(encoder_outputs=BaseModelOutput(last_hidden_state=h), attention_mask=(x != PAD).long(), do_sample=True, temperature=a.temperature, top_p=a.top_p, top_k=50, min_length=2, max_new_tokens=1000 if a.acc else 600,
                                   decoder_start_token_id=PAD, pad_token_id=PAD, bos_token_id=1, eos_token_id=EOS, use_cache=True).tolist()
            for i, t in zip(ix, y):
                cut += EOS not in t
                ns = decode([v for v in t[1:] if v not in (EOS, PAD)], ids[i][0])        # 只取旋律聲部來評分
                poly.append(len(ns) - len({v[0] for v in ns}))
                G[i] = C.to_gap(ns)
        if a.limit is None:
            C.save(a.name, seed, np.stack(G))
        else:
            for i in range(3):
                print("答案", C.notes(M[i][C.LO:C.HI]), "\n生成", C.notes(G[i]))
        print(f"用時 {time.time() - t0:.0f} 秒；超過長度上限 {cut} 段；同一時間超過一個音的平均 {np.mean(poly):.2f} 個／段", flush=True)


if __name__ == "__main__":
    main()
