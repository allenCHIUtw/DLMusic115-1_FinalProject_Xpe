"""沿用 hum_noise/evaluate.py；條件名稱加 +snap 表示同一個 checkpoint、推論前先吸附哼唱。"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/hum_noise")]
import evaluate as E
from dataloader.hum_snap import snap_hum
load = E.load_model


class Snapped:
    """包在模型外面：先處理 hum，再呼叫原模型。"""
    def __init__(self, m): self.m = m
    def eval(self): self.m.eval(); return self
    def __call__(self, x, mask, chord, hum, *a, **k): return self.m(x, mask, chord, snap_hum(hum, mask), *a, **k)


def load_model(path, dev):
    path = Path(path); snap = "+snap" in path.name
    m, c = load(path.with_name(path.name.replace("+snap", "")), dev)
    return (Snapped(m) if snap else m), c


E.load_model = load_model
if __name__ == "__main__":
    E.main()
