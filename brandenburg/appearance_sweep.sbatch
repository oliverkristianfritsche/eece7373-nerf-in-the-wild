#!/bin/bash
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --exclude=d[4052-4055]
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --job-name=bg_appearance
#SBATCH --output=logs/%x.%j.out
#
# Appearance sweep (brandenburg/nerfw_appearance_sweep.py): NeRF-W rendered from one fixed camera
# while its appearance embedding moves between a dark, a median and a bright training photograph,
# next to the mesh of the same model, which does not change. -> figures/brandenburg_appearance.gif
# Needs brandenburg/make_gifs.sbatch first (cameras.json with the camera below, and its mesh
# render) and nerf2mesh_runs/brandenburg_data/images (small copies of the training photographs,
# from brandenburg/n2m_prepare_data.sbatch) to rank the photographs by brightness.
# Cluster-specific: the excluded nodes are H200 GPUs, too new for torch 1.7.1.
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
cd "$ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
CAM=${CAM:-84113133_8624314215}
"$PY_NERFW" code/brandenburg/nerfw_appearance_sweep.py --repo "$NERF_PL" --root_dir "$BRANDENBURG" \
  --ckpt "${CKPT:-pretrained/nerfw_branden/scale2_epoch.29.ckpt}" \
  --cameras brandenburg_out/cameras.json --camera "$CAM" \
  --photos nerf2mesh_runs/brandenburg_data/images \
  --mesh_render "anim_tmp/bg_views/mesh_$CAM.png" --out figures/brandenburg_appearance.gif
echo JOB_DONE
