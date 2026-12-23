#!/bin/bash
# 任务-036 服务器环境（第 1 步）。只动 /gemini/code/zoo/tbl36 和 /gemini/code/envs/tbl36。
set -x
Z=/gemini/code/zoo/tbl36
mkdir -p $Z/{code,inputs,out,weights,repos,tmp} $Z/inputs/bg
cat > $Z/env.sh <<'E'
export HF_HOME=/gemini/code/cache/hf
export TORCH_HOME=/gemini/code/cache/torch
export PIP_CACHE_DIR=/gemini/code/cache/pip
export CONDA_PKGS_DIRS=/gemini/code/cache/conda_pkgs
export TMPDIR=/gemini/code/zoo/tbl36/tmp
export HF_ENDPOINT=https://hf-mirror.com
E
source $Z/env.sh
export PATH=/root/miniconda3/bin:$PATH

if [ ! -x /gemini/code/envs/tbl36/bin/python ]; then
  conda create -p /gemini/code/envs/tbl36 python=3.11 -y -c conda-forge --override-channels || exit 11
fi
PY=/gemini/code/envs/tbl36/bin/python
$PY -m pip install -q --upgrade pip setuptools wheel || exit 12
$PY -m pip install -q torch==2.5.1 torchvision==0.20.1 || exit 13
$PY -m pip install -q opencv-python-headless pycocotools huggingface_hub einops timm || exit 14

cd $Z/repos
if [ ! -d sam2 ]; then
  git clone -q https://github.com/facebookresearch/sam2.git sam2 || exit 21
fi
cd sam2 && git checkout -q 2b90b9f5ceec907a1c18123530e92e794ad901a4 || exit 22
SAM2_BUILD_CUDA=0 $PY -m pip install -q --no-build-isolation -e . || exit 23

cd $Z/repos
if [ ! -d Depth-Anything-V2 ]; then
  git clone -q https://github.com/DepthAnything/Depth-Anything-V2.git || exit 24
fi
cd Depth-Anything-V2 && git checkout -q a561b849ebae10a6f5ef49e26c83cbbcd36c71bf || exit 25

$PY -c "import torch, cv2, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__, 'cv2', cv2.__version__)"
$PY -c "import sam2; print('sam2 ok', sam2.__file__)"
echo ENV_DONE
