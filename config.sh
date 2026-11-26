#!/bin/bash
# Shared settings, sourced by every job script in this repository.
#
# ROOT is the working directory on the cluster. It holds this code (ROOT/code), the Python
# environments, the data, the checkpoints and every output. Jobs are submitted from ROOT:
#
#     cd "$ROOT" && sbatch code/nerfw/train_eval.sbatch
#
# so SLURM_SUBMIT_DIR identifies it. Set NERFW_ROOT to use a different directory.

ROOT=${NERFW_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
CODE=$ROOT/code
if [ ! -f "$CODE/config.sh" ]; then
  echo "config.sh: '$ROOT' is not the project root (no code/config.sh)." >&2
  echo "           cd to the project root before running sbatch, or set NERFW_ROOT." >&2
  exit 1
fi

# ---- pinned third-party code and data -------------------------------------------------------
# The two upstream repositories are git submodules of this repository (external/), pinned to
# the commits below. deploy.sh copies them to the cluster with the rest of the code and
# refuses to deploy if a submodule is at a different commit.
NERF_PL_REPO=https://github.com/kwea123/nerf_pl.git
NERF_PL_COMMIT=2dd2759619e435c66de48395b115207092967947      # head of branch "nerfw"
NERF2MESH_REPO=https://github.com/ashawkey/nerf2mesh.git
NERF2MESH_COMMIT=ec7f930ccf768ba4d6e602360b4a6ff0300fe9c8    # main, 2024-11-11
BLENDER_VERSION=3.6.23
# Original NeRF-synthetic .blend files. The NeRF authors' own link (bmild/nerf issue #59) is
# dead; this is the community re-upload linked in bmild/nerf issue #198.
BLEND_ZIP_DRIVE_ID=1NQu8ULQJzcilaiAR8WrNXmvg-lReABjI
BLEND_ZIP_SHA256=941a54c783d2c392da47be7f9359ca36da4f755819e0c2812d89a9f032e93fea

# ---- locations under ROOT -------------------------------------------------------------------
NERF_PL=$CODE/external/nerf_pl              # submodule kwea123/nerf_pl, run unmodified
NERF2MESH_SRC=$CODE/external/nerf2mesh      # submodule ashawkey/nerf2mesh, pristine
NERF2MESH=$ROOT/nerf2mesh                   # working copy of it (patched + built extensions),
                                            # created by nerf2mesh/setup_nerf2mesh.sbatch
PY_NERFW=$ROOT/env/bin/python               # Python 3.8, torch 1.7.1 (NeRF-W repo)
PY_MESH=$ROOT/env_mesh/bin/python           # Python 3.10, Open3D (mesh evaluation)
PY_N2M=$ROOT/env_n2m/bin/python             # Python 3.10, torch 2.x (nerf2mesh)
LEGO=$ROOT/data/nerf_synthetic/lego
BRANDENBURG=$ROOT/data/phototourism/brandenburg_gate
BLENDER=$ROOT/tools/blender-$BLENDER_VERSION-linux-x64/blender
UV=${UV:-$(command -v uv 2>/dev/null || echo "$HOME/.local/bin/uv")}

# ---- keep every cache and config file inside ROOT (home quotas on clusters are small) -------
export XDG_CACHE_HOME=$ROOT/.cache
export XDG_CONFIG_HOME=$ROOT/.config
export MPLCONFIGDIR=$ROOT/.cache/mpl
export PIP_CACHE_DIR=$ROOT/.pip-cache
export UV_CACHE_DIR=$ROOT/.uv-cache
export UV_PYTHON_INSTALL_DIR=$ROOT/.uv-python
export TORCH_HOME=$ROOT/.cache/torch
mkdir -p "$ROOT/logs" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$MPLCONFIGDIR"
