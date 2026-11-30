#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=setup_nerf2mesh
#SBATCH --output=logs/%x.%j.out
#
# One-time setup for nerf2mesh (ashawkey/nerf2mesh): make a working copy of the pinned source, build
# its Python 3.10 / torch 2.1.0+cu121 environment and compile its CUDA extensions.
#
# Runs as a job because login nodes kill package installs. No GPU is needed: compiling CUDA
# code only needs nvcc (cuda module). Needs `uv` (https://docs.astral.sh/uv/).
# The script can be submitted again; steps that are already done are skipped.
#
#   cd <project root> && sbatch code/nerf2mesh/setup_nerf2mesh.sbatch
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
source "$CODE/nerf2mesh/n2m_env.sh"
cd "$ROOT"
echo "host=$(hostname) job=$SLURM_JOB_ID $(nvcc --version | tail -2 | head -1) $(gcc --version | head -1)"

# 1) working copy of the pinned source (submodule external/nerf2mesh, deployed to
#    $NERF2MESH_SRC). The extensions are built in the working copy, and one patch is applied.
#    A submodule checked out on Windows can have CRLF line endings; upstream has LF.
if [ ! -f "$NERF2MESH/main.py" ]; then
  cp -a "$NERF2MESH_SRC" "$NERF2MESH"
  find "$NERF2MESH" -type f \( -name '*.py' -o -name '*.sh' -o -name '*.cu' -o -name '*.cpp' \
    -o -name '*.h' -o -name '*.txt' -o -name '*.md' -o -name '*.html' -o -name '.gitignore' \
    -o -name LICENSE \) -exec sed -i 's/\r$//' {} +
fi
grep nerf2mesh "$CODE/DEPLOYED_VERSIONS" || true
# one-line fix of the NeRF-synthetic loader; the reason is in the header of the patch file
N2M_PATCH=$CODE/nerf2mesh/nerf2mesh_blender_mask.patch
if patch -d "$NERF2MESH" -p1 -R -f -s --dry-run < "$N2M_PATCH" >/dev/null 2>&1; then
  echo "already applied: $N2M_PATCH"
else
  patch -d "$NERF2MESH" -p1 < "$N2M_PATCH"
fi
echo "--- working copy $NERF2MESH compared with $NERF2MESH_SRC (expected: the patch only)"
diff -ru --strip-trailing-cr "$NERF2MESH_SRC" "$NERF2MESH" \
  -x .git -x build -x '*.egg-info' -x __pycache__ || true
echo "---"

# 2) environment
if [ ! -x "$PY_N2M" ]; then
  "$UV" python install 3.10
  "$UV" venv --python 3.10 --seed "$N2M_ENV"
fi
PIP="$PY_N2M -m pip"
# setuptools < 70: torch 2.1's extension builder imports pkg_resources.packaging, removed in 70.
$PIP install "setuptools==69.5.1" "wheel==0.44.0"
$PIP install numpy==1.26.4
$PIP install torch==2.1.0+cu121 torchvision==0.16.0+cu121 \
  --index-url https://download.pytorch.org/whl/cu121
# requirements.txt of nerf2mesh, with versions fixed. Differences from that file:
#   opencv-python-headless instead of opencv-python (same cv2 module, no X11 dependency)
#   pymeshlab 2023.12.post2 is the release current at the pinned commit ("update pymeshlab")
#   torchmetrics is left out (only referenced in commented-out code)
#   tiny-cuda-nn (README) is left out: only used with --tcnn
$PIP install numpy==1.26.4 scipy==1.14.1 \
  rich==13.9.4 tqdm==4.67.1 ninja==1.11.1.1 packaging==24.2 \
  lpips==0.1.4 pandas==2.2.3 trimesh==4.5.3 PyMCubes==0.1.4 torch-ema==0.3 \
  dearpygui==2.0.0 matplotlib==3.9.2 tensorboardX==2.6.2.2 "protobuf==4.25.5" \
  opencv-python-headless==4.10.0.84 imageio==2.36.0 imageio-ffmpeg==0.5.1 \
  pymeshlab==2023.12.post2 xatlas==0.0.9 scikit-learn==1.5.2 \
  fvcore==0.1.5.post20221221 iopath==0.1.10
# prebuilt wheels that match Python 3.10 / torch 2.1.0 / CUDA 12.1
$PIP install \
  "https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt210/pytorch3d-0.7.5-cp310-cp310-linux_x86_64.whl" \
  "https://data.pyg.org/whl/torch-2.1.0%2Bcu121/torch_scatter-2.1.2%2Bpt21cu121-cp310-cp310-linux_x86_64.whl"
# nvdiffrast v0.3.3 (compiles its plugins at first use, in the GPU jobs)
$PIP install "git+https://github.com/NVlabs/nvdiffrast@729261dc64c4241ea36efda84fbf532cc8b425b8"

# 3) EGL/OpenGL headers and linker names for nvdiffrast's OpenGL plugin (see n2m_env.sh).
#    libglvnd v1.7.0 is the version of the libGL.so.1 / libEGL.so.1 installed on the nodes.
if [ ! -f "$N2M_GLVND/include/EGL/egl.h" ]; then
  git clone -q --depth 1 --branch v1.7.0 https://github.com/NVIDIA/libglvnd.git "$N2M_GLVND"
fi
echo "libglvnd headers at $(git -C "$N2M_GLVND" rev-parse HEAD)"
mkdir -p "$N2M_GL_LINK"
ln -sfn /usr/lib64/libGL.so.1 "$N2M_GL_LINK/libGL.so"
ln -sfn /usr/lib64/libEGL.so.1 "$N2M_GL_LINK/libEGL.so"

# 4) nerf2mesh's own CUDA extensions. Same as its scripts/install_ext.sh, plus
#    --no-build-isolation because each setup.py imports torch.
#    TORCH_CUDA_ARCH_LIST: without it torch asks the GPU of the build node which architecture
#    to compile for, and fails on a node without GPU. 7.0 is the oldest GPU of the cluster
#    (V100); "+PTX" adds intermediate code that the driver compiles for newer GPUs when the
#    extension is loaded.
cd "$NERF2MESH"
for ext in raymarching gridencoder freqencoder shencoder; do
  TORCH_CUDA_ARCH_LIST="7.0+PTX" $PIP install --no-build-isolation "./$ext"
done
cd "$ROOT"

# 5) download the VGG weights of the LPIPS metric and check that everything imports.
#    Modules that need OpenGL libraries may fail to import on a CPU node; that is reported
#    here and checked for real at the start of every GPU job (train_eval.sbatch), which is also
#    where the nvdiffrast plugins are compiled.
"$PY_N2M" - "$NERF2MESH" <<'EOF'
import sys, importlib
import torch, torchvision, numpy
print("torch", torch.__version__, "torchvision", torchvision.__version__, "numpy", numpy.__version__,
      "built for CUDA", torch.version.cuda)
assert torch.__version__ == "2.1.0+cu121" and numpy.__version__ == "1.26.4"

for name in ["_raymarching_mob", "_gridencoder", "_freqencoder", "_shencoder"]:
    m = importlib.import_module(name)
    print("extension", name, "->", m.__file__)

import lpips
lpips.LPIPS(net="vgg")
print("lpips vgg weights ok")

failed = []
for name in ["nvdiffrast", "nvdiffrast.torch", "pytorch3d", "torch_scatter", "pymeshlab", "xatlas",
             "mcubes", "trimesh", "cv2", "sklearn", "torch_ema", "tensorboardX", "imageio",
             "dearpygui.dearpygui", "rich"]:
    try:
        m = importlib.import_module(name)
        print("import", name, getattr(m, "__version__", ""))
    except Exception as e:
        failed.append(name)
        print("WARNING import", name, "failed:", repr(e))

# the nerf2mesh modules themselves (this is what main.py imports)
sys.path.insert(0, sys.argv[1])
try:
    import nerf.utils, nerf.network, nerf.provider, nerf.gui
    print("nerf2mesh modules import ok")
except Exception as e:
    failed.append("nerf2mesh modules")
    print("WARNING nerf2mesh modules failed to import:", repr(e))
print("IMPORT_FAILURES", failed)
EOF
echo "=== pip freeze ==="
$PIP freeze
echo SETUP_DONE
