#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=n2m_brandenburg_data
#SBATCH --output=logs/%x.%j.out
#
# Prepare the Brandenburg Gate photographs for nerf2mesh: one common image size, a COLMAP model
# that matches it, and the transform between the nerf2mesh frame and the NeRF-W (nerf_pl) frame.
# See n2m_prepare_data.py. Needs brandenburg_out/scene_info.json (brandenburg/nerfw_mesh.sbatch)
# and the nerf2mesh environment (nerf2mesh/setup_nerf2mesh.sbatch).
#
#   cd <project root> && sbatch code/brandenburg/n2m_prepare_data.sbatch
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
export PYTHONNOUSERSITE=1
cd "$ROOT"

rm -rf "$ROOT/nerf2mesh_runs/brandenburg_data"     # output of this script, rebuilt from scratch
"$PY_N2M" "$CODE/brandenburg/n2m_prepare_data.py" \
  --repo "$NERF2MESH" --root_dir "$BRANDENBURG" \
  --scene_info "$ROOT/brandenburg_out/scene_info.json" \
  --out "$ROOT/nerf2mesh_runs/brandenburg_data" --size 480 320
echo "JOB_DONE"
