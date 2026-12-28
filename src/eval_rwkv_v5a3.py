"""【V5A3】MIDI-RWKV（arXiv 2506.13001）的四個客觀指標：CP、GS、PCHE、F1。只看驗證集，不改模型。

每個指標都是「補全段」和「原曲同一段」逐小節比較，只算遮罩區的小節。token 先用 src/generate_v5a3.parts_of
還原成音符（起點、長度、音高），所以和 demo 聽到的是同一份音符。

    CP    每小節切 16 格，每格算正在發聲的音級向量（12 維），沿時間做長度 8 格（T/2）的移動平均，
          兩邊同一格取 cosine，再對所有格平均。越高越好。（Lu & Su 2018）
    GS    每小節 16 格的起音有無（0/1），GS = 1 − 兩邊不同的格數 / 16；沒有起音的格子對上也算。越高越好。（Wu & Yang 2020）
    PCHE  每小節的音級直方圖（以音符個數計）取熵（log2），|H(原曲) − H(補全)|。越低越好。（Wu & Yang 2020）
    F1    2|原曲 ∩ 補全| / (|原曲| + |補全|)；音符 = (起音格, 音高)，不看音長。論文沒有定義比對規則，這是我們的選擇。

範圍：melody 只看 MELODY；all 把旋律、低音、和聲合併（和聲沒有八度，F1 在 all 只比音級）。

和 MIDI-Metrics（Rizzotti 2025）的實作可能有細節差異，待確認：
    - 移動平均在邊界只平均存在的格；兩個向量都是零時 cosine 記 1、只有一個是零時記 0
    - PCHE 在兩邊都沒有音的小節不計；只有一邊沒有音時，該邊的熵記 0

所有視窗先把分子分母加總再相除；95% 信賴區間以歌為單位 bootstrap。哼唱設定同 eval_v5a3 的預設（σ = 1、全部用真人誤差移植）。

    python src/eval_rwkv_v5a3.py runs/<a> runs/<b> --names a b --max-stretch 1.25
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.POPloader_v5a3 import STEPS_PER_BAR  # noqa: E402
from Models.hum_chord_transformer_v5a3 import load_model  # noqa: E402
from src.eval_v5a3 import Sets, ci, run_model  # noqa: E402
from src.generate_v5a3 import parts_of  # noqa: E402
from src.validate import mean  # noqa: E402

SCOPES = ("melody", "all")
KEYS = tuple(f"{m}_{s}" for s in SCOPES for m in ("CP", "GS", "PCHE", "F1"))


def note_list(tok, scope):
    parts = parts_of(tok, with_acc=scope == "all")
    return [(s, l, p) for name, ns, _ in parts for s, l, p, _ in ns]


def chroma_steps(notes, lo, hi):
    c = np.zeros((hi - lo, 12))
    for s, l, p in notes:
        a, b = max(s, lo), min(s + l, hi)
        if a < b:
            c[a - lo:b - lo, p % 12] = 1
    return c


def moving_avg(x, w):
    k = np.ones(w)
    num = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0, x)
    return num / np.convolve(np.ones(len(x)), k, "same")[:, None]


def cosine(a, b):
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    out = np.where((na == 0) & (nb == 0), 1.0, 0.0)
    ok = (na > 0) & (nb > 0)
    out[ok] = (a[ok] * b[ok]).sum(1) / (na[ok] * nb[ok])
    return out


def entropy(pcs):
    if not len(pcs):
        return 0.0
    h = np.bincount(np.asarray(pcs) % 12, minlength=12) / len(pcs)
    h = h[h > 0]
    return float(-(h * np.log2(h)).sum())


def score(gen, tgt, mask):
    """(T, 4) token -> {指標: (分子, 分母)}"""
    idx = np.flatnonzero(mask)
    lo, hi = int(idx[0]), int(idx[-1]) + 1
    bars = range(lo, hi, STEPS_PER_BAR)
    out = {}
    for scope in SCOPES:
        g, t = note_list(gen, scope), note_list(tgt, scope)
        cg, ct = (moving_avg(chroma_steps(n, lo, hi), STEPS_PER_BAR // 2) for n in (g, t))
        cp = cosine(cg, ct)
        gs = pche = 0.0
        n_pche = 0
        for b in bars:
            og, ot = np.zeros(STEPS_PER_BAR, bool), np.zeros(STEPS_PER_BAR, bool)
            og[[s - b for s, _, _ in g if b <= s < b + STEPS_PER_BAR]] = True
            ot[[s - b for s, _, _ in t if b <= s < b + STEPS_PER_BAR]] = True
            gs += 1 - (og ^ ot).mean()
            pg = [p for s, _, p in g if b <= s < b + STEPS_PER_BAR]
            pt = [p for s, _, p in t if b <= s < b + STEPS_PER_BAR]
            if pg or pt:
                pche, n_pche = pche + abs(entropy(pg) - entropy(pt)), n_pche + 1
        key = (lambda s, p: (s, p)) if scope == "melody" else (lambda s, p: (s, p % 12))
        sg = {key(s, p) for s, _, p in g if lo <= s < hi}
        st = {key(s, p) for s, _, p in t if lo <= s < hi}
        out |= {f"CP_{scope}": (float(cp.sum()), len(cp)), f"GS_{scope}": (gs, len(bars)),
                f"PCHE_{scope}": (pche, n_pche), f"F1_{scope}": (2 * len(sg & st), len(sg) + len(st))}
    return out


def _selftest():
    rng = np.random.default_rng(0)
    T = 16 * STEPS_PER_BAR
    tok = np.zeros((T, 4), np.int64)
    tok[:, 0] = np.where(rng.random(T) < 0.3, rng.integers(60, 72, T), 128)
    tok[:, 1] = np.where(rng.random(T) < 0.2, rng.integers(36, 50, T), 128)
    tok[:, 2] = np.where(rng.random(T) < 0.2, rng.integers(1, 4096, T), 0)
    tok[:, 3] = 4
    mask = np.zeros(T, bool)
    mask[64:128] = True
    s = score(tok, tok, mask)
    same = {k: v[0] / v[1] if v[1] else float("nan") for k, v in s.items()}
    print("  原曲對原曲：", {k: round(v, 3) for k, v in same.items()})
    ok = all(abs(same[f"{m}_{sc}"] - 1) < 1e-9 for m in ("CP", "GS", "F1") for sc in SCOPES) and \
        all(abs(same[f"PCHE_{sc}"]) < 1e-9 for sc in SCOPES)
    print("  ✓ 自己比自己：CP、GS、F1 = 1，PCHE = 0" if ok else "  ✗ 自己比自己不對")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", type=Path, nargs="*")
    p.add_argument("--names", nargs="+")
    p.add_argument("--conds", nargs="+", default=["aligned", "free:0.5"])
    p.add_argument("--dataset", choices=("pop909", "pop909_cl"), default="pop909")
    p.add_argument("--max-stretch", type=float, default=0.0)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path)
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        sys.exit(0 if _selftest() else 1)
    if not a.names or len(a.names) != len(a.checkpoints):
        sys.exit("--names 的數量要和 checkpoint 相同")
    for k, v in dict(set="pop", split="val", data_root=None, mask_bars=[2, 4], sigma=1.0, bank_p=1.0, no_acc=False,
                     warp_fit=None, seed=0, batch_size=64, workers=2, rounds=10).items():
        setattr(a, k, v)
    out = a.out or ROOT / "runs" / "eval_v5a3" / f"rwkv_{'pop' if a.dataset == 'pop909' else 'cl'}_val"
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaded = {n: load_model(c, device) for n, c in zip(a.names, a.checkpoints)}
    sets = Sets(a, next(iter(loaded.values()))[1]["theta"])
    report = {}
    for cond in a.conds:
        for name, (m, ck) in loaded.items():
            loader = sets(cond, m.hum_k, ck.get("chord_path", "bar"))
            ds, songs = loader.dataset, loader.dataset.songs_of()
            refs = [{k: v.numpy() for k, v in ds[i].items() if k in ("target", "mask")} for i in range(len(ds))]
            rows = {}
            for tag, chord_on in (("chord", True),):
                gens, _ = run_model(m, loader, device, a, chord_on, True)
                sc = [score(g, r["target"], r["mask"]) for g, r in zip(gens, refs)]
                rows[tag] = {k: np.array([x[k] for x in sc], float) for k in KEYS}
                np.savez_compressed(out / f"{name}_{cond.replace(':', '')}_{tag}.npz", songs=np.array(songs), **rows[tag])
                report.setdefault(cond, {}).setdefault(name, {})[tag] = {
                    k: {"mean": mean(v), "ci95": ci(v, songs)} for k, v in rows[tag].items()}
                print(f"{cond:9s} {name:12s} {tag:7s} " + "  ".join(
                    f"{k} {report[cond][name][tag][k]['mean']:.3f}" for k in KEYS) + f"  ({len(songs)} 視窗)", flush=True)
            (out / "result.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "conds": report}, indent=1))
    print(f"結果寫在 {out}/result.json")


if __name__ == "__main__":
    main()
