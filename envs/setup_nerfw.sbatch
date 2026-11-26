#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=setup_nerfw
#SBATCH --output=logs/%x.%j.out
#
# One-time setup for the NeRF-W reproduction (kwea123/nerf_pl, branch nerfw):
# build the repo's Python 3.8 / torch 1.7.1 environment, download the lego scene and the
# three lego checkpoints released by the repo author. The repo itself is the submodule
# external/nerf_pl, already on the cluster through deploy.sh.
#
# Runs as a job because login nodes kill package installs. Needs `uv` (https://docs.astral.sh/uv/).
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
cd "$ROOT"

# 1) code: the pinned submodule
if [ ! -f "$NERF_PL/train.py" ]; then
  echo "external/nerf_pl is empty. Run 'git submodule update --init' locally, then deploy.sh." >&2
  exit 1
fi
cat "$CODE/DEPLOYED_VERSIONS"

# 2) environment. Versions are the ones in the repo's requirements.txt; the extra pins are
#    what an old stack needs today:
#      setuptools 59.5  keeps distutils.version, which torch 1.7.1's tensorboard import uses
#      numpy 1.19.5     the code uses aliases removed in later numpy
#      protobuf<=3.20   for the tensorboard that pytorch-lightning 1.1.5 pulls in
#    torch 1.7.1+cu110 supports V100 / A100 / T4 GPUs, not newer ones (e.g. H200).
if [ ! -x "$PY_NERFW" ]; then
  "$UV" python install 3.8
  "$UV" venv --python 3.8 --seed "$ROOT/env"
fi
"$PY_NERFW" -m pip install "setuptools==59.5.0" wheel
"$PY_NERFW" -m pip install \
  torch==1.7.1+cu110 torchvision==0.8.2+cu110 \
  -f https://download.pytorch.org/whl/torch_stable.html \
  numpy==1.19.5 pytorch-lightning==1.1.5 einops==0.3.0 test-tube==0.7.5 \
  kornia==0.4.1 opencv-python-headless==4.5.1.48 matplotlib==3.3.3 \
  imageio==2.9.0 imageio-ffmpeg==0.4.2 pandas==1.1.5 torch_optimizer==0.1.0 \
  "protobuf<=3.20.3" "pillow==8.4.0" "PyYAML==5.4.1" \
  PyMCubes==0.1.2 trimesh==3.9.1 networkx==2.5 scipy==1.5.4

# 3) data: NeRF-synthetic "lego"
mkdir -p "$ROOT/data/nerf_synthetic"
if [ ! -f "$LEGO/transforms_train.json" ]; then
  cd "$ROOT/data/nerf_synthetic"
  curl -sSL --retry 3 -o lego.zip \
    https://huggingface.co/datasets/nerfbaselines/nerfbaselines-data/resolve/main/blender/lego.zip
  unzip -q -o lego.zip
  cd "$ROOT"
fi

# 4) lego checkpoints released by the repo author (GitHub releases of kwea123/nerf_pl)
for tag in nerfa_color nerfu_occ nerfw_all; do
  mkdir -p "$ROOT/pretrained/$tag"
  if [ ! -s "$ROOT/pretrained/$tag/epoch.19.ckpt" ]; then
    curl -sSL --retry 3 -o "$ROOT/pretrained/$tag/epoch.19.ckpt" \
      "https://github.com/kwea123/nerf_pl/releases/download/$tag/epoch.19.ckpt"
  fi
done
ls -la "$ROOT"/pretrained/*

"$PY_NERFW" - <<'EOF'
import torch, torchvision, pytorch_lightning, kornia, numpy, cv2, PIL
print("torch", torch.__version__, "tv", torchvision.__version__,
      "pl", pytorch_lightning.__version__, "kornia", kornia.__version__,
      "numpy", numpy.__version__, "cv2", cv2.__version__, "PIL", PIL.__version__)
EOF
echo SETUP_DONE
