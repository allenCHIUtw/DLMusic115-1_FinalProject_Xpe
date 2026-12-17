"""找到並呼叫 MuseScore 4 命令列（讀譜、轉檔、發聲共用）。"""
import os
import shutil
import subprocess
from pathlib import Path


def find_musescore():
    """順序：環境變數 MUSESCORE → ~/.local/opt 的安裝版（版本新的優先）→ PATH。

    安裝版排在 PATH 前面：這台電腦 PATH 上的 AppImage 4.7.3 輸出 WAV 會失敗（exit 51），4.7.7 正常。
    """
    if os.environ.get("MUSESCORE"):
        return os.environ["MUSESCORE"]
    local = sorted((Path.home() / ".local/opt").glob("musescore-studio-*/bin/mscore4portable"))
    if local:
        return str(local[-1])
    return next((p for n in ("mscore", "musescore", "mscore4portable") if (p := shutil.which(n))), None)


def convert(src, dst, timeout=300):
    """用 MuseScore 把 src 轉成 dst，格式由副檔名決定。"""
    exe = find_musescore()
    if exe is None:
        raise RuntimeError("找不到 MuseScore；請安裝，或用環境變數 MUSESCORE 指定執行檔")
    dst = Path(dst)
    dst.unlink(missing_ok=True)
    r = subprocess.run([exe, "-o", str(dst), str(src)], capture_output=True, timeout=timeout,
                       env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    if r.returncode or not dst.exists():
        raise RuntimeError(f"MuseScore 轉檔失敗（exit {r.returncode}）：{src} → {dst}\n"
                           + r.stderr.decode(errors="replace")[-500:])
    return dst
