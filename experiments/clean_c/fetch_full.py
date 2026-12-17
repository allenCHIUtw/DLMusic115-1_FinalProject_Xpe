"""下載 HumTrans TRAIN、VALID 全部錄音到獨立的資料根目錄（不動原本的 ~/data/HumTrans，免得改變 hum_follow 的 VALID 200 段）。
已有的錄音是連結，會跳過。不處理 TEST（已全部在本機）。"""
import ast, io, json, struct, sys, threading, time, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, requests
src = (Path(__file__).resolve().parents[1] / "hum_noise/fetch_humtrans.py").read_text()
tree = ast.parse(src)      # 只取 URL、get、Remote、one 的定義，不執行原本的下載流程
tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) or
             (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "URL")]
exec(compile(tree, "fetch", "exec"))
root = Path(sys.argv[1])
infos = {Path(i.filename).stem: i for i in zipfile.ZipFile(Remote()).infolist() if i.filename.endswith(".wav")}
keys = json.loads((root / "train_valid_test_keys.json").read_text())
out = root / "wav_data_sync_with_midi"
want = [k for s in ("TRAIN", "VALID") for k in keys[s] if k in infos and (root / "midi_data" / f"{k}.mid").exists()]
todo = [k for k in want if not (out / f"{k}.wav").exists()]
print(f"需要 {len(want)}，待下載 {len(todo)}，{sum(infos[k].file_size for k in todo)/1e9:.1f} GB", flush=True)
t = time.time()
with ThreadPoolExecutor(12) as ex:
    for j, _ in enumerate(ex.map(one, todo), 1):
        if j % 200 == 0: print(j, "/", len(todo), f"{time.time()-t:.0f}s", flush=True)
print("完成", len(list(out.glob("*.wav"))), flush=True)
