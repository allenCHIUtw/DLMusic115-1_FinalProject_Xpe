"""【V5A1】Xpe 版，從 115_1_DLmusic_Final_project_team15 的 models/hum_chord_transformer_v3.py 複製、獨立維護（說明見 README_v5A1.md）。

v3：哼唱＋和弦條件式 MIDI 補全 Transformer（圖 hum_chord_infilling_v3.png (A) 藍色區、(B)）。

    輸入嵌入  H⁰ = E(x̃) + P + BΦ
              E 是四個 stream（mel, bass, harm, vel）的 embedding 相加；P 是正弦位置編碼；
              Φ = W_c e(φ(c_k))，φ ∈ {∅, φ_abs, φ_rel}，B 把每小節的和弦廣播到 16 格，只加在遮罩小節（c_M）
    哼唱編碼  C = LN([c_∅; b · E_h(h̃)])（v5 式 10）
              E_h = 每格特徵投影 + P_M（和 x̃ 共用位置編碼）→ hum_layers 層雙向編碼層（v5 新增，0 = v3）；
              偽哼唱與真人哼唱共用同一個 E_h，不加來源類別。
              ∅ token 接在編碼層之後：沒有哼唱（b = 0）時 C 只剩它，cross-attention 仍有東西可看
    小節位置  bar_pos=True 時 H⁰ 再加 P^bar_{t mod 16}（v5 式 5 的選做項）
    第 ℓ 層（pre-LN，FFN 在 ×N 迴圈內）
        U  = H^{ℓ−1} + SA(LN(H^{ℓ−1}))             雙向，沒有因果遮罩
        V  = U + tanh(α_ℓ) · CA(LN(U), C)           Q = H，K/V = C
        H^ℓ = V + FFN(LN(V))
        α_ℓ 初始為 0、CA 的 W_o 正常初始化：兩者不可同時為 0，否則 ∂L/∂α = ∂L/∂W_o = 0 永遠學不動。
        gate=False 時 α 固定（tanh(α) 換成 1），從零訓練時 gate 只是穩定技巧。
    輸出頭    LN → Linear → softmax，每個 stream 一個：p_θ = Π_k p_θ^k ∈ Δ^{|V|}

條件 dropout：forward 的 chord_on / hum_on（每筆一個 bool）關掉時，和弦嵌入乘 0、哼唱只剩 ∅。
同一個模型因此可以算 NLL(·|∅)、NLL(·|c)、NLL(·|h̃)、NLL(·|c, h̃)。

    python Models/hum_chord_transformer_v5a1.py     # 自我檢查：shape、參數量、條件開關、gate 梯度
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_degrade_v5a1 import N_HUM_FEAT  # noqa: E402
from dataloader.POPloader_v5a1 import N_IN, N_OUT, STEPS_PER_BAR  # noqa: E402
from Models.simple_transformer import ChordEncoder, MHAttention, PositionalEmbedding  # noqa: E402


class HumEncoderLayer(nn.Module):
    """E_h 的一層（v5）：pre-LN，哼唱格之間的雙向 self-attention → FFN；padding 格不當 key。"""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.sa = CrossAttention(dim, heads, dropout)           # q、k、v 都來自哼唱本身
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, c, valid):
        y = self.ln1(c)
        c = c + self.drop(self.sa(y, y, valid))
        return c + self.drop(self.ffn(self.ln2(c)))


class HumEncoder(nn.Module):
    """E_h：逐格的哼唱特徵 -> d 維，加上遮罩格的位置編碼 P_M，再過 layers 層雙向編碼層。"""

    def __init__(self, dim, max_rel=24, layers=0, heads=8, dropout=0.1):
        super().__init__()
        self.max_rel = max_rel
        self.pitch = nn.Embedding(2 * max_rel + 2, dim)        # 四捨五入的相對音高；最後一個 = 無聲
        self.feat = nn.Sequential(nn.Linear(5, dim), nn.GELU(), nn.Linear(dim, dim))
        self.layers = nn.ModuleList(HumEncoderLayer(dim, heads, dropout) for _ in range(layers))
        self.null = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.norm = nn.LayerNorm(dim)

    def forward(self, hum, mask, hum_on, pe):
        """hum (B, T, 3)、mask (B, T)、hum_on (B,) bool、pe (≥T, d) -> C (B, 1+L, d)、valid (B, 1+L)"""
        B, T, _ = hum.shape
        count = mask.sum(1)
        L = int(count.max())
        order = torch.sort((~mask).to(torch.int8), dim=1, stable=True).indices[:, :L]   # 遮罩格依時間排前面
        h = hum.gather(1, order.unsqueeze(-1).expand(-1, -1, hum.size(-1)))
        rel, voiced, onset = h.unbind(-1)
        idx = torch.where(voiced > 0, rel.round().clamp(-self.max_rel, self.max_rel) + self.max_rel,
                          torch.full_like(rel, 2 * self.max_rel + 1)).long()
        ang = 2 * math.pi * rel / 12
        feats = torch.stack([rel / 12, torch.sin(ang) * voiced, torch.cos(ang) * voiced, voiced, onset], -1)
        c = self.pitch(idx) + self.feat(feats) + pe[order]
        cells = torch.arange(L, device=mask.device)[None] < count[:, None]
        if len(self.layers):
            keys = cells.clone()
            keys[:, 0] = True                                   # 沒有遮罩格的樣本也至少有一個 key，避免 NaN
            for layer in self.layers:
                c = layer(c, keys)
        valid = cells & hum_on[:, None]
        c = torch.cat([self.null.expand(B, 1, -1).to(c.dtype), c], 1)
        valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=mask.device), valid], 1)
        return self.norm(c), valid


class CrossAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)      # W_o：正常初始化（gate 從 0 開始，所以 W_o 不能也是 0）

    def forward(self, u, c, valid):
        B, T, D = u.shape
        L, H = c.size(1), self.heads
        q = self.q(u).view(B, T, H, -1).transpose(1, 2)
        k, v = self.kv(c).view(B, L, 2, H, -1).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :],
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(o.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    """(B) 圖：pre-LN，SA → gated CA → FFN，三個殘差。"""

    def __init__(self, dim, heads, dropout, gate=True):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.sa = MHAttention(dim, heads, dropout)
        self.ca = CrossAttention(dim, heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)
        self.alpha = nn.Parameter(torch.zeros(())) if gate else None

    def gate(self):
        return torch.tanh(self.alpha) if self.alpha is not None else 1.0

    def forward(self, h, c, valid):
        u = h + self.drop(self.sa(self.ln1(h)))
        v = u + self.gate() * self.drop(self.ca(self.ln2(u), c, valid))
        return v + self.drop(self.ffn(self.ln3(v)))


class HumChordTransformer(nn.Module):
    def __init__(self, chord="rel", dim=256, layers=8, heads=8, dropout=0.1, gate=True, max_len=512,
                 hum_layers=0, bar_pos=False):
        """hum_layers：E_h 的雙向編碼層數（v5 用 2–4；0 = v3）。bar_pos：加小節內位置嵌入（v5 式 5）。
        兩者的預設值讓 v3／v3.5 的 checkpoint 照常載入。"""
        super().__init__()
        self.embed = nn.ModuleList(nn.Embedding(n, dim) for n in N_IN)
        for e in self.embed:
            nn.init.normal_(e.weight, std=dim ** -0.5)
        self.scale = math.sqrt(dim / len(N_IN))      # 四個 stream 相加後，每維的量級和 PE 相當
        self.pos = PositionalEmbedding(dim, max_len)
        self.chord = ChordEncoder(chord, dim)
        self.hum = HumEncoder(dim, layers=hum_layers, heads=heads, dropout=dropout)
        self.bar_pos = nn.Embedding(STEPS_PER_BAR, dim) if bar_pos else None
        if bar_pos:
            nn.init.normal_(self.bar_pos.weight, std=0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(dim, heads, dropout, gate) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.heads = nn.ModuleList(nn.Linear(dim, n) for n in N_OUT)

    def forward(self, x, mask, chord, hum, chord_on=None, hum_on=None, select=None):
        """x (B, T, 4)、mask (B, T)、chord (B, bars, 4)、hum (B, T, 3)、chord_on / hum_on (B,) bool。

        回傳每個 stream 的 logits：select=None 時 (B, T, n_k)；給了 (B, T) bool 時只算那些格，(N, n_k)。
        """
        B, T, _ = x.shape
        ones = torch.ones(B, dtype=torch.bool, device=x.device)
        chord_on = ones if chord_on is None else chord_on
        hum_on = ones if hum_on is None else hum_on
        h = sum(e(x[..., k]) for k, e in enumerate(self.embed)) * self.scale + self.pos(T)
        if self.bar_pos is not None:
            h = h + self.bar_pos(torch.arange(T, device=x.device) % STEPS_PER_BAR)
        if self.chord.cond != "none":
            h = h + self.chord(chord, mask) * chord_on[:, None, None].to(h.dtype)
        c, valid = self.hum(hum, mask, hum_on, self.pos.pe)
        h = self.drop(h)
        for block in self.blocks:
            h = block(h, c, valid)
        h = self.norm(h)
        if select is not None:
            h = h[select]
        return [head(h) for head in self.heads]


def stream_nll(logits, target, mask):
    """每筆資料每個 stream 在遮罩區的 −log p 總和 (B, 4)，以及遮罩格數 (B,)。logits 為 select=None 的輸出。"""
    out = []
    for k, lg in enumerate(logits):
        nll = F.cross_entropy(lg.float().transpose(1, 2), target[..., k], reduction="none")
        out.append((nll * mask).sum(1))
    return torch.stack(out, 1), mask.sum(1)


def ce_loss(logits_sel, target, mask):
    """L_CE = −(1/|M|) Σ_{t∈M} log p_t(x_t)，log p_t 是四個 stream 相加。logits_sel 為 select=mask 的輸出。"""
    tgt = target[mask]
    parts = [F.cross_entropy(lg.float(), tgt[:, k]) for k, lg in enumerate(logits_sel)]
    return sum(parts), torch.stack([p.detach() for p in parts])


def build(args):
    return HumChordTransformer(**args)


def load_model(path, device="cpu"):
    """讀 v3 checkpoint（run 資料夾或 .pt），回傳 (model.eval(), ck)。"""
    path = Path(path)
    path = path / "best.pt" if path.is_dir() else path
    ck = torch.load(path, map_location=device, weights_only=False)
    model = HumChordTransformer(**ck["model_args"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck


# ---------------------------------------------------------------- 自我檢查

def _selftest():
    torch.manual_seed(0)
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'✓' if cond else '✗'} {name}")

    B, T = 3, 16 * STEPS_PER_BAR
    x = torch.stack([torch.randint(0, n, (B, T)) for n in N_OUT], -1)
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[0, 64:96] = True
    mask[1, 128:192] = True
    mask[2, 32:96] = True
    xin = torch.where(mask[..., None], torch.tensor(N_OUT), x)
    chord = torch.stack([torch.randint(0, 12, (B, 16)), torch.randint(1, 16, (B, 16)),
                         torch.randint(0, 12, (B, 16)), torch.randint(0, 2, (B, 16))], -1)
    hum = torch.zeros(B, T, 3)
    hum[..., 0] = torch.randn(B, T) * 3 * mask
    hum[..., 1] = mask.float()
    hum[..., 2] = (torch.rand(B, T) < 0.3) & mask

    m = HumChordTransformer("rel", dim=64, layers=2, heads=4, hum_layers=2, bar_pos=True).eval()
    out = m(xin, mask, chord, hum)
    check("輸出 shape " + str([tuple(o.shape) for o in out]), all(o.shape == (B, T, n) for o, n in zip(out, N_OUT)))
    sel = m(xin, mask, chord, hum, select=mask)
    check("select=mask 和全部算再取出相同", all(torch.allclose(a[mask], b, atol=1e-5) for a, b in zip(out, sel)))

    with torch.no_grad():
        off = torch.zeros(B, dtype=torch.bool)
        base = m(xin, mask, chord, hum, hum_on=off)
        other = hum.clone(); other[..., 0] += 5
        check("gate α = 0 時哼唱不影響輸出", all(torch.allclose(a, b, atol=1e-5)
                                          for a, b in zip(base, m(xin, mask, chord, other))))
        for blk in m.blocks:
            blk.alpha.fill_(1.0)
        a1 = m(xin, mask, chord, hum)
        check("α ≠ 0 時哼唱會影響輸出", (a1[0] - m(xin, mask, chord, other)[0]).abs().max() > 1e-4)
        check("hum_on=False 時哼唱內容不影響輸出", all(torch.allclose(a, b, atol=1e-5) for a, b in zip(
            m(xin, mask, chord, hum, hum_on=off), m(xin, mask, chord, other, hum_on=off))))
        ch2 = chord.clone(); ch2[..., 0] = (ch2[..., 0] + 3) % 12
        check("chord_on=False 時和弦內容不影響輸出", all(torch.allclose(a, b, atol=1e-5) for a, b in zip(
            m(xin, mask, chord, hum, chord_on=off), m(xin, mask, ch2, hum, chord_on=off))))
        check("遮罩外的和弦不影響輸出", all(torch.allclose(a, b, atol=1e-5) for a, b in zip(
            a1, m(xin, mask, torch.where(mask.view(B, 16, 16).any(-1)[..., None], chord, ch2), hum))))
        solo = m(xin[1:2], mask[1:2], chord[1:2], hum[1:2])
        check("批次中其他樣本不影響結果（遮罩長度不同、有 padding）",
              all(torch.allclose(a[1:2], b, atol=1e-4) for a, b in zip(a1, solo)))

    # gate 從 0 開始仍學得動：α 和 W_o 都有梯度
    m2 = HumChordTransformer("rel", dim=64, layers=2, heads=4).train()
    loss, _ = ce_loss(m2(xin, mask, chord, hum, select=mask), x, mask)
    loss.backward()
    g_alpha = m2.blocks[0].alpha.grad.abs().item()
    check(f"α = 0 時 ∂L/∂α ≠ 0（{g_alpha:.2e}）", g_alpha > 0)
    m3 = HumChordTransformer("rel", dim=64, layers=2, heads=4, gate=False).train()
    loss, _ = ce_loss(m3(xin, mask, chord, hum, select=mask), x, mask)
    loss.backward()
    check("gate=False 時 CA 的 W_o 有梯度", m3.blocks[0].ca.out.weight.grad.abs().sum() > 0)

    big = HumChordTransformer("rel")
    n = sum(p.numel() for p in big.parameters())
    check(f"正式設定 d=256、N=8：{n / 1e6:.2f}M 參數（圖上估 10–20M）", 10e6 <= n <= 20e6)
    for k in (2, 4):
        n5 = sum(p.numel() for p in HumChordTransformer("rel", hum_layers=k, bar_pos=True).parameters())
        print(f"  v5（E_h {k} 層、小節位置）：{n5 / 1e6:.2f}M 參數")
    print("全部通過" if ok else "有項目沒通過")
    return ok


if __name__ == "__main__":
    sys.exit(0 if _selftest() else 1)
