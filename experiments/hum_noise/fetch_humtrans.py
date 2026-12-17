"""只從 HuggingFace 的 all_wav.zip 取出本實驗需要的錄音（HTTP Range），不必下載 14.7 GB。

TRAIN 300 段、VALID 200 段（抽樣方式和 humtrans_v3.list_pairs(seed=0) 相同），TEST 全部。
"""
import io, json, struct, sys, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

URL = "https://huggingface.co/datasets/dadinghh2/HumTrans/resolve/main/all_wav.zip"
root = Path(sys.argv[1])


def get(a, b):
    for k in range(6):
        try:
            r = requests.get(URL, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
            if r.status_code == 206:
                return r.content
        except requests.RequestException:
            pass
        import time; time.sleep(2 ** k)
    raise RuntimeError(f"下載失敗 {a}-{b}")


class Remote(io.RawIOBase):
    def __init__(self):
        self.size, self.pos = int(requests.get(URL, headers={"Range": "bytes=0-0"}, timeout=60).headers["Content-Range"].split("/")[1]), 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, o, w=0):
        self.pos = o + (0, self.pos, self.size)[w]
        return self.pos
    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0: return b""
        d = get(self.pos, self.pos + n - 1)
        self.pos += n
        return d


infos = {Path(i.filename).stem: i for i in zipfile.ZipFile(Remote()).infolist() if i.filename.endswith(".wav")}
print(len(infos), "個 wav 在 zip 裡")
with zipfile.ZipFile(root / "all_midi.zip") as z:
    (root / "midi_data").mkdir(exist_ok=True)
    for n in z.namelist():
        if n.endswith(".mid"):
            (root / "midi_data" / Path(n).name).write_bytes(z.read(n))
keys, want = json.loads((root / "train_valid_test_keys.json").read_text()), []
for split, limit in (("TRAIN", 300), ("VALID", 200), ("TEST", None)):
    ks = [k for k in keys[split] if k in infos and (root / "midi_data" / f"{k}.mid").exists()]
    if limit:
        ks = [ks[i] for i in np.sort(np.random.default_rng(0).choice(len(ks), limit, replace=False))]
    print(split, len(ks))
    want += ks
out = root / "wav_data_sync_with_midi"
out.mkdir(exist_ok=True)


def one(k):
    i, dst = infos[k], out / f"{k}.wav"
    if dst.exists() and dst.stat().st_size == i.file_size:
        return
    d = get(i.header_offset, i.header_offset + 30 + 1024 + i.compress_size)
    n, m = struct.unpack("<HH", d[26:30])
    raw = d[30 + n + m:30 + n + m + i.compress_size]
    raw = zlib.decompress(raw, -15) if i.compress_type == 8 else raw
    assert zlib.crc32(raw) == i.CRC, k
    tmp = dst.with_suffix(".tmp"); tmp.write_bytes(raw); tmp.rename(dst)


with ThreadPoolExecutor(12) as ex:
    for j, _ in enumerate(ex.map(one, want), 1):
        if j % 200 == 0: print(j, "/", len(want), flush=True)
print("完成", len(list(out.glob("*.wav"))))
