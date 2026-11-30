#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=threshold_raw_check
#SBATCH --output=logs/%x.%j.out
#
# Why does NeRF-W's Chamfer distance jump above density threshold 40 in the threshold sweep?
# The sweep evaluates the largest connected component of each mesh. This job re-extracts the
# meshes at the high thresholds, keeps the unfiltered ("raw") mesh as well, and scores both:
# if the raw mesh is still accurate, the jump comes from the component filter (the model
# splits into pieces and only one is kept), not from the model's density.
# Output: results_cd/lego_threshold_raw_check.txt. The extraction lines in the log give the
# number of components and the bounds of the largest one.
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd "$ROOT"
THRESHOLDS=${THRESHOLDS:-"40 60 80"}
GRID=512
mkdir -p meshes/sweep_raw results_cd

PREDS=""
extract () {  # name, flags
  local ckpt="runs/ckpts/$1/epoch=19.ckpt"
  if [ ! -f "$ckpt" ]; then echo "skip $1: no checkpoint"; return; fi
  echo "=== extract $1"
  "$PY_NERFW" code/nerfw/extract_mesh.py --repo "$NERF_PL" --ckpt_path "$ckpt" $2 \
    --N_grid "$GRID" --sigma_threshold $THRESHOLDS --out_prefix "meshes/sweep_raw/$1" | grep -E "^thr|sigma grid"
  for t in $THRESHOLDS; do
    PREDS="$PREDS meshes/sweep_raw/$1_N${GRID}_s${t}_raw.ply meshes/sweep_raw/$1_N${GRID}_s${t}_largest.ply"
  done
}
extract nerf_orig ""
extract nerf_all  ""
extract nerfw_all "--encode_a --encode_t"

"$PY_MESH" code/mesh_eval/eval_cd.py --gt gt/lego_gt.ply --transforms "$LEGO/transforms_test.json" \
  --mode author --N 250000 --pred $PREDS | tee results_cd/lego_threshold_raw_check.txt
echo JOB_DONE
