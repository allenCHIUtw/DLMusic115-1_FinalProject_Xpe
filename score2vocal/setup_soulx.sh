#!/usr/bin/env bash
# 安裝 SoulX-Singer（歌聲合成，Apache-2.0）到本資料夾，不影響其他環境。約需 10 GB。
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
UV=${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}
export UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=4
COMMIT=81aeb3ae772c70093c3de74dc23c92d983801ae4
REPO=third_party/SoulX-Singer
mkdir -p third_party models/soulx
if [ ! -d $REPO ]; then
  git clone -q https://github.com/Soul-AILab/SoulX-Singer.git $REPO
  git -C $REPO checkout -q $COMMIT
fi
[ -d .venv-soulx ] || "$UV" venv -q --python 3.11 .venv-soulx
# 原作者指定 torch 2.2；RTX 50 系列需要 CUDA 12.8 版，所以用 2.7.1
"$UV" pip install -q --python .venv-soulx/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1 torchaudio==2.7.1
"$UV" pip install -q --python .venv-soulx/bin/python "numpy<2" transformers==4.41.2 accelerate==1.11.0 omegaconf==2.3.0 \
  librosa==0.11.0 soundfile==0.13.1 einops==0.8.2 tqdm scipy==1.15.3
[ -f models/soulx/model.pt ] || { curl -L --fail --retry 5 -C - -o models/soulx/model.pt.part \
  https://huggingface.co/Soul-AILab/SoulX-Singer/resolve/main/model.pt; mv models/soulx/model.pt.part models/soulx/model.pt; }
echo "完成"
