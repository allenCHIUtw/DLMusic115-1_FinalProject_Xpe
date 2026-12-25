"""用十篇論文的指標評估 v5a2、v5a3（公式在 metrics.py，直接沿用）。不訓練、不改模型，只讀 checkpoint。只用驗證集。

frontend  哼唱 → 音符（不經模型）：#1 #2 的 COn／COnP／COnPOff／只看音高
replace   A 曲挖空，放進 B 曲的真人哼唱（A = POP909-CL val，B = HumTrans VALID；--datasets 可換回原版）：
            像不像 B   音符級 F1，對 B 的正確旋律，容許整段移調（_keyinv）；hum_acc
            接不接得上 A  和弦音比例、接縫跳進、H1、dH1、gs_cross
            和 A 原段的分布  D_P、D_D、Yang & Lerch
restore   A 曲挖空，用 A 自己的旋律做模擬哼唱補回去（有標準答案）：NLL、D_P、D_D、COnP、四選一

replace 的系統
    original    A 原段（真實音樂的參考值）
    paste_song  另一首 POP909 的原曲片段直接貼進來（不經模型的下限）
    rule        B 的哼唱自動移調後逐格貼上，伴奏沿用 A 原段（實際使用時伴奏本來就在）
    <模型>/hum、<模型>/nohum

    HUMTRANS_ROOT=~/data/HumTrans_full POP909_ROOT=… POP909_CL_ROOT=… python experiments/paper_metrics/evaluate_v5.py \\
        --v5a2 ../ALLEN_V5_drive/v5a2_best.pt --v5a3 ../ALLEN_V5_drive/v5a3_cl_best.pt --old ../v35_merge/runs/clean_c/models
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]
import metrics as M  # noqa: E402
from dataloader.hum_data_v5a3 import R_FINE, ErrorBank, load_fine, load_records  # noqa: E402
from dataloader.hum_degrade_v5a3 import hum_features, token_notes  # noqa: E402
from dataloader.hum_draft_v5a3 import paste_tokens  # noqa: E402
from dataloader.hum_warp_v5a3 import make_hum  # noqa: E402
from dataloader.humtrans_audio_v5a3 import best_segment, hum_grid, list_pairs  # noqa: E402
from dataloader.POPloader_v5a3 import HARM, MEL, STEPS_PER_BAR, VEL, POP909FreeHum, pack_hum  # noqa: E402
from Models.hum_chord_transformer_v5a3 import load_model  # noqa: E402
from src.eval_v5a3 import score  # noqa: E402
from src.generate_v5a3 import infill  # noqa: E402
from src.real_hum_v3 import hum_acc  # noqa: E402
from src.validate import diff_ci, mean, seam_jumps  # noqa: E402

FILTERED = Path(os.environ.get("HUMTRANS_FILTERED_VALID", Path.home() / "data/HumTrans_cnn/filtered_valid"))
SEC = 0.125                      # 一格的秒數（120 BPM）；50 ms 容許誤差 = 必須在同一格
KINDS = {"COn": {"pitch_tol": 1e9}, "COnP": {}, "COnPOff": {"offset": True}, "pitch_only": {"onset_tol": 5.0}}
NOTE = tuple(KINDS)
CTX = ("chord", "chord_mel", "jump", "H1_mask", "dH1", "gs_cross", "D_P", "D_D")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- 逐段指標

def as_sec(col):
    return [(a * SEC, b * SEC, p) for a, b, p in M.line_notes(col)]


def note_counts(ref, est, shifts):
    """{指標: (2·配對數, 估計音數 + 參考音數)}，各指標取最好的整段移調；全部視窗加總後相除 = F1。"""
    out = {}
    for name, kw in KINDS.items():
        best = 0
        if ref and est:
            best = max(M.note_prf(ref, [(a, b, p + k) for a, b, p in est], **kw)[3]
                       for k in ((0,) if name == "COn" else shifts))
        out[name] = (2 * best, len(ref) + len(est))
    return out


def row_replace(job):
    seq, target, mask, chord_ref, ref = job
    val = lambda v: (0.0, 0.0) if v is None or not np.isfinite(v) else (float(v), 1.0)
    out = dict(note_counts(as_sec(ref), as_sec(seq[mask, MEL]), range(-36, 37)))
    out["hum_acc"] = hum_acc(seq[mask, MEL], ref)[0]
    s = score(seq, target, mask, chord_ref, np.zeros(0, int))
    out["chord"] = s["chord"]
    out["chord_mel"] = tuple(np.add(s["ctr_melody_single"], s["ctr_melody_multi"]))
    out["jump"] = seam_jumps(seq[:, MEL], mask)
    c, d = M.context_scores(seq, mask), M.polyffusion_oa(seq, target, mask)
    return out | {k: val(c[k]) for k in ("H1_mask", "dH1", "gs_cross")} | {k: val(d[k]) for k in ("D_P", "D_D")}


def row_restore(job):
    seq, target, mask, chord_ref = job
    val = lambda v: (0.0, 0.0) if not np.isfinite(v) else (float(v), 1.0)
    d = M.polyffusion_oa(seq, target, mask)
    s = score(seq, target, mask, chord_ref, np.zeros(0, int))
    return {**note_counts(as_sec(target[mask, MEL]), as_sec(seq[mask, MEL]), (0,)), "D_P": val(d["D_P"]), "D_D": val(d["D_D"]),
            "chord": s["chord"], "jump": seam_jumps(seq[:, MEL], mask)}


def rows_of(ex, fn, jobs):
    r = list(ex.map(fn, jobs, chunksize=16))
    return {k: np.array([x[k] for x in r], float) for k in r[0]}


# ---------------------------------------------------------------- 一、前端

def _front(args):
    name, wav, mid, rec = args
    g = hum_grid(wav, mid)
    L = len(g["tokens"])
    edges = np.interp(np.arange(L * R_FINE + 1) / R_FINE, np.arange(L + 1), g["edges"])
    refs = {"raw": (g["notes"], edges)}                             # MIDI 時間軸
    f = FILTERED / f"{name}_onsets_offsets.txt"
    if f.exists():
        oo = np.loadtxt(f, ndmin=2) / 44100
        if len(oo) == len(g["notes"]):                              # 錄音時間軸
            refs["filtered"] = ([(a, b, n[2]) for (a, b), n in zip(oo, g["notes"])], edges + g["lag"])
    return {r: M.frontend_scores(ref, M.grid_notes(rec["pitch"].astype(float), rec["onset"], e)) for r, (ref, e) in refs.items()}


def frontend(ex, recs):
    by = {r["name"]: r for r in recs}
    res = list(ex.map(_front, [(*p, by[p[0]]) for p in list_pairs(split="VALID") if p[0] in by], chunksize=8))
    out = {}
    for ref in ("raw", "filtered"):
        ss = [r[ref] for r in res if ref in r]
        out[ref] = {"n": len(ss), **{k: (np.mean([s[k] for s in ss], 0).tolist() if isinstance(v, tuple) else
                                         float(np.mean([s[k] for s in ss]))) for k, v in ss[0].items()}}
    return out


# ---------------------------------------------------------------- 二、replace

def pair_windows(recs, dataset, limit=None):
    """每段真人哼唱（4 小節優先，不夠長用 2）配一個 POP909 val 視窗。只看錄音與長度配對，和模型無關。"""
    A = {c: POP909FreeHum("val", dataset=dataset, chord_path=c, cond="aligned", sigma=0.0) for c in ("bar", "token")}
    ds = A["token"]
    rng = np.random.default_rng(0)
    pool = {m: [int(i) for i in rng.permutation(len(ds)) if ds.items[i][4][1] == m] for m in ds.mask_bars}
    used, out = dict.fromkeys(pool, 0), []
    for rec in recs[:limit]:
        n = len(rec["tokens"])
        coarse = np.where(np.isfinite(rec["pitch"]).reshape(n, R_FINE).mean(1) >= 0.5, 60.0, np.nan)
        for m in sorted(pool, reverse=True):
            L = m * STEPS_PER_BAR
            s = best_segment(rec["tokens"], coarse, L)
            if s is None:
                continue
            i = pool[m][used[m] % len(pool[m])]
            used[m] += 1
            it = ds[i]
            out.append({"a": {k: it[k].numpy() for k in ("x", "target", "mask", "chord_ref")},
                        "chord": {c: A[c][i]["chord"].numpy() for c in A}, "song": ds.items[i][0], "m": m,
                        "tune": rec["name"].split("_")[1], "name": rec["name"], "ref": rec["tokens"][s:s + L].astype(np.int64),
                        "pitch": rec["pitch"][s * R_FINE:(s + L) * R_FINE], "onset": rec["onset"][s * R_FINE:(s + L) * R_FINE]})
            break
    return out


def hum_for(w, K, cond, chord, weights):
    lo, hi = np.flatnonzero(w["a"]["mask"])[[0, -1]] + (0, 1)
    p, o = make_hum(w["pitch"], w["onset"], token_notes(w["ref"]), hi - lo, K, R_FINE, cond, None, np.random.default_rng(0))
    return p, o, pack_hum(p, o, len(w["a"]["x"]), K, w["a"]["x"][:, MEL], lo, hi, chord, weights)


@torch.no_grad()
def gen_v5(model, ck, W, cond, hum_on, seed, bs=64):
    path, w8 = ck.get("chord_path", "bar"), tuple(ck["weights"])
    items = []
    for w in W:
        _, _, (hum, draft, _) = hum_for(w, model.hum_k, cond, w["chord"][path], w8)
        items.append({"x": w["a"]["x"], "mask": w["a"]["mask"], "chord": w["chord"][path], "hum": hum, "draft": draft})
    g, out = torch.Generator(DEV).manual_seed(seed), []
    for i in range(0, len(items), bs):
        b = {k: torch.from_numpy(np.stack([q[k] for q in items[i:i + bs]])).to(DEV) for k in items[0]}
        out += list(infill(model, b, True, hum_on, 0.2, g, 10).cpu().numpy())
    return out


@torch.no_grad()
def gen_old(path, W, cond, hum_on, seed, bs=128):
    """舊主幹 a_c（v3 架構）：每小節和弦、逐格哼唱、推論前吸附、溫度 0.8，和 evaluate.py 相同。"""
    from Models.hum_chord_transformer_v3 import load_model as load_old
    from src.generate_v3 import infill as infill_old
    from evaluate import snap_hum
    model, _ = load_old(path, DEV)
    X = {k: [] for k in ("x", "mask", "chord", "hum")}
    for w in W:
        mk = w["a"]["mask"]
        p, o = make_hum(w["pitch"], w["onset"], token_notes(w["ref"]), int(mk.sum()), 1, R_FINE, cond, None, np.random.default_rng(0))
        h = np.zeros((len(mk), 3), np.float32)
        h[mk] = hum_features(p, o)
        for k, v in (("x", w["a"]["x"]), ("mask", mk), ("chord", w["chord"]["bar"][::STEPS_PER_BAR, :4]), ("hum", h)):
            X[k].append(v)
    X = {k: torch.from_numpy(np.stack(v)).to(DEV) for k, v in X.items()}
    X["hum"] = snap_hum(X["hum"], X["mask"])
    g, out = torch.Generator(DEV).manual_seed(seed), []
    for i in range(0, len(W), bs):
        z = slice(i, i + bs)
        n = len(X["x"][z])
        on = lambda v: torch.full((n,), v, dtype=torch.bool, device=DEV)
        out += list(infill_old(model, X["x"][z], X["mask"][z], X["chord"][z], X["hum"][z], on(True), on(hum_on), 0.8, g).cpu().numpy())
    return out


def replace(ex, recs, models, a, dataset):
    W = pair_windows(recs, dataset, a.limit)
    tunes = [w["tune"] for w in W]
    print(f"\n[replace] A = {dataset} val × B = HumTrans VALID：{len(W)} 組、B {len(set(tunes))} 首、A {len({w['song'] for w in W})} 首、"
          f"4 小節 {sum(w['m'] == 4 for w in W)} 組", flush=True)
    jobs = lambda G: [(g, w["a"]["target"], w["a"]["mask"], w["a"]["chord_ref"], w["ref"]) for g, w in zip(G, W)]
    gens = {"original": [[w["a"]["target"] for w in W]]}
    ps = []
    for i, w in enumerate(W):
        c = next(W[(i + d) % len(W)] for d in range(1, len(W)) if W[(i + d) % len(W)]["m"] == w["m"] and W[(i + d) % len(W)]["song"] != w["song"])
        q = w["a"]["target"].copy()
        q[w["a"]["mask"]] = c["a"]["target"][c["a"]["mask"]]
        ps.append(q)
    gens["paste_song"] = [ps]
    res = {"n": len(W), "tunes": len(set(tunes)), "conds": {}}
    for cond in a.conds:
        G = dict(gens)
        rule = []
        for w in W:
            p, o, (_, _, k) = hum_for(w, 1, cond, w["chord"]["token"], models["v5a3"][1]["weights"])
            q = w["a"]["target"].copy()
            q[w["a"]["mask"], MEL] = paste_tokens(p, o, k)
            rule.append(q)
        G["rule"] = [rule]
        for n, (m, ck) in models.items():
            for h in ("hum", "nohum"):
                G[f"{n}/{h}"] = [gen_v5(m, ck, W, cond, h == "hum", s) for s in a.seeds]
        if a.old:
            for h in ("hum", "nohum"):
                G[f"a_c/{h}"] = [gen_old(a.old / f"a_c_s{s}", W, cond, h == "hum", 0) for s in range(3)]
        R = {}
        for n, runs in G.items():
            rr = [rows_of(ex, row_replace, jobs(g)) for g in runs]
            R[n] = {k: sum(r[k] for r in rr) for k in rr[0]}
        diffs = {}
        pairs = [("v5a3/hum", "v5a2/hum"), ("v5a2/hum", "v5a2/nohum"), ("v5a3/hum", "v5a3/nohum"),
                 ("v5a2/hum", "rule"), ("v5a3/hum", "rule"), ("v5a2/hum", "original"), ("v5a3/hum", "original")]
        pairs += [("v5a2/hum", "a_c/hum"), ("v5a3/hum", "a_c/hum")] if "a_c/hum" in R else []
        for x, y in pairs:
            diffs[f"{x} − {y}"] = {k: {q: v for q, v in diff_ci(R[x][k], tunes, R[y][k], tunes).items() if q in ("diff", "ci95")}
                                   for k in R[x]}
        feats = {n: [M.sample_features(g, w["a"]["mask"]) for g, w in zip(runs[0], W)] for n, runs in G.items() if "nohum" not in n}
        yl = {n: M.set_oa_kld(f, feats["original"]) for n, f in feats.items()}
        res["conds"][cond] = {"table": {n: {k: mean(v) for k, v in r.items()} for n, r in R.items()}, "diff": diffs, "yang_lerch": yl}
        show(res["conds"][cond], cond)
        np.savez_compressed(a.out / f"gen_{dataset}_{cond.replace(':', '')}.npz", names=np.array([w["name"] for w in W]),
                            songs=np.array([w["song"] for w in W]), mask=np.stack([w["a"]["mask"] for w in W]),
                            **{n.replace("/", "_"): np.stack(r[0]) for n, r in G.items()})
    return res


def show(r, cond):
    keys = (*NOTE, "hum_acc", *CTX)
    print(f"== {cond}\n{'':14s}" + "".join(f"{k:>11s}" for k in keys))
    for n, t in r["table"].items():
        print(f"{n:14s}" + "".join(f"{t[k]:11.3f}" for k in keys))
    for n, d in r["diff"].items():
        print(f"  {n}: " + "  ".join(f"{k} {d[k]['diff']:+.3f}[{d[k]['ci95'][0]:+.3f},{d[k]['ci95'][1]:+.3f}]" for k in keys))
    print("  Yang & Lerch  OA/多樣性比")
    for n, y in r["yang_lerch"].items():
        print(f"  {n:12s}" + "  ".join(f"{k} {v['OA']:.2f}/{v['intra_gen'] / max(v['intra_ref'], 1e-9):.2f}" for k, v in y.items()), flush=True)


# ---------------------------------------------------------------- 三、restore

@torch.no_grad()
def cell_logp(model, b, hum_on, chord_on=True):
    B = len(b["x"])
    on = lambda v: torch.full((B,), v, dtype=torch.bool, device=DEV)
    with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
        lg = model(b["x"], b["mask"], b["chord"], b["hum"], b["draft"], on(chord_on), on(hum_on), select=b["mask"])
    return [x.float().log_softmax(-1) for x in lg]


def restore(ex, models, a, dataset, m):
    bank, out = ErrorBank(load_records("TRAIN")), {}
    for n, (model, ck) in models.items():
        ds = POP909FreeHum("val", dataset=dataset, chord_path=ck.get("chord_path", "bar"), cond="free:0", K=model.hum_k, mask_bars=(m,),
                           sigma=1.0, theta=ck["theta"], bank=bank, bank_p=1.0, max_stretch=1.25, weights=tuple(ck["weights"]), limit=a.limit)
        songs, L = ds.songs_of(), m * STEPS_PER_BAR
        batches = [{k: v.to(DEV) for k, v in b.items()} for b in torch.utils.data.DataLoader(ds, 64)]
        tgt = torch.cat([b["target"][b["mask"]].view(-1, L, 4) for b in batches])
        N, r = len(ds), {"n": len(ds), "songs": len(set(songs))}
        lp = {}
        for tag, h, c in (("hum", True, True), ("nohum", False, True), ("context", False, False)):
            parts = [cell_logp(model, b, h, c) for b in batches]
            lp[tag] = [torch.cat([p[k] for p in parts]).view(N, L, -1).cpu() for k in range(4)]
            nll = [-lp[tag][k].gather(-1, tgt[..., k:k + 1].cpu()).mean().item() for k in range(4)]
            r[f"NLL_{tag}"] = dict(zip(("mel", "bass", "harm", "vel"), nll)) | {"sum": sum(nll)}
        # 四選一：正確答案 + 3 個候選，看模型給誰最高的對數機率（不給哼唱）
        rng, sa, tc = np.random.default_rng(0), np.array(songs), tgt.cpu()
        for level in ("easy", "hard"):                             # easy：候選來自別首歌；hard：同一首歌的其他位置
            cand, keep = np.zeros((N, 3), int), np.ones(N, bool)
            for i in range(N):
                ok = np.flatnonzero(sa != sa[i] if level == "easy" else (sa == sa[i]))
                ok = [j for j in ok if j != i and not torch.equal(tc[j], tc[i])]
                if len(ok) < 3:
                    keep[i] = False
                else:
                    cand[i] = rng.choice(ok, 3, replace=False)
            for tag in ("nohum", "context"):
                sc = np.stack([sum(lp[tag][k].gather(-1, t[..., k:k + 1]).sum((1, 2)) for k in range(4)).numpy()
                               for t in (tc, *(tc[torch.from_numpy(cand[:, q])] for q in range(3)))], 1)
                r[f"choice_{level}_{tag}"] = {"acc": float((sc[keep].argmax(1) == 0).mean()), "n": int(keep.sum())}
        T = [{k: b[k].cpu().numpy() for k in ("target", "mask", "chord_ref")} for b in batches]
        full = [(t["target"][i], t["mask"][i], t["chord_ref"][i]) for t in T for i in range(len(t["target"]))]
        for tag, h in (("hum", True), ("nohum", False)):
            rr = []
            for s in a.seeds:
                g = torch.Generator(DEV).manual_seed(s)
                G = [q for b in batches for q in infill(model, b, True, h, 0.2, g, 10).cpu().numpy()]
                rr.append(rows_of(ex, row_restore, [(q, *f) for q, f in zip(G, full)]))
            r[tag] = {k: mean(sum(x[k] for x in rr)) for k in rr[0]}
        o = rows_of(ex, row_restore, [(f[0], *f) for f in full])
        r["original"] = {k: mean(o[k]) for k in ("chord", "jump")}
        out[n] = r
        print(f"\n[restore] {dataset} 遮 {m} 小節 {n}\n" + json.dumps(r, ensure_ascii=False, default=lambda v: round(v, 3)), flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--v5a2", type=Path, required=True)
    p.add_argument("--v5a3", type=Path, required=True)
    p.add_argument("--old", type=Path, help="舊主幹 a_c_s0–2 所在資料夾（選用）")
    p.add_argument("--conds", nargs="+", default=["free:0", "aligned"])
    p.add_argument("--datasets", nargs="+", default=["pop909_cl"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="v5 的抽樣 seed（v5 只有一個訓練 seed）")
    p.add_argument("--limit", type=int)
    p.add_argument("--jobs", type=int, default=7)
    p.add_argument("--out", type=Path, default=ROOT / "runs/paper_metrics_v5")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    recs = load_fine("VALID")
    res = {"args": {k: str(v) for k, v in vars(a).items()}}
    with ProcessPoolExecutor(a.jobs) as ex:
        res["frontend"] = frontend(ex, recs[:a.limit])
        for r, t in res["frontend"].items():
            print(f"[frontend] {r} n={t['n']} " + "  ".join(f"{k}{s} {t[k + s][2]:.3f}" for s in ("", "_octinv", "_keyinv") for k in NOTE)
                  + "  " + "  ".join(f"{k} {t[k]:.3f}" for k in ("ND", "PU", "split", "merged")), flush=True)
        models = {"v5a2": load_model(a.v5a2, DEV), "v5a3": load_model(a.v5a3, DEV)}
        for d in a.datasets:
            res[f"replace_{d}"] = replace(ex, recs, models, a, d)
            for m in (4, 2):
                res[f"restore_{d}_{m}"] = restore(ex, models, a, d, m)
            (a.out / "VALID.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    print(f"\n寫入 {a.out}/VALID.json")


if __name__ == "__main__":
    main()
