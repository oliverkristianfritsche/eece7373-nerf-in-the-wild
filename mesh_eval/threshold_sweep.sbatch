#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=threshold_sweep
#SBATCH --output=logs/%x.%j.out
#
# How much do the mesh results depend on the density threshold, which is a free choice?
# For each trained lego model: marching cubes at a range of thresholds (one density grid,
# 512^3), Chamfer distance of every mesh to the ground truth (author protocol, N = 250000),
# and a plot of Chamfer against threshold: figures/chamfer_vs_threshold.png and
# results_cd/lego_threshold_sweep.txt. Models whose checkpoint does not exist are skipped.
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd "$ROOT"
THRESHOLDS=${THRESHOLDS:-"5 10 15 20 30 40 60 80"}
GRID=512
mkdir -p meshes/sweep results_cd figures

sweep () {  # name, checkpoint, flags
  if [ ! -f "$2" ]; then echo "skip $1: no checkpoint"; return; fi
  if ! ls "meshes/sweep/$1_N${GRID}_s"*_largest.ply >/dev/null 2>&1; then
    echo "=== extract $1"
    "$PY_NERFW" code/nerfw/extract_mesh.py --repo "$NERF_PL" --ckpt_path "$2" $3 \
      --N_grid "$GRID" --sigma_threshold $THRESHOLDS --out_prefix "meshes/sweep/$1" | grep -E "^thr|sigma grid"
    rm -f meshes/sweep/"$1"_N${GRID}_s*_raw.ply      # only the largest component is evaluated
  fi
  for t in $THRESHOLDS; do PREDS="$PREDS meshes/sweep/$1_N${GRID}_s${t}_largest.ply"; done
}
PREDS=""
sweep nerf_orig  "runs/ckpts/nerf_orig/epoch=19.ckpt"  ""
sweep nerf_all   "runs/ckpts/nerf_all/epoch=19.ckpt"   ""
sweep nerfw_all  "runs/ckpts/nerfw_all/epoch=19.ckpt"  "--encode_a --encode_t"
sweep nerfa_all  "runs/ckpts/nerfa_all/epoch=19.ckpt"  "--encode_a"
sweep nerfu_all  "runs/ckpts/nerfu_all/epoch=19.ckpt"  "--encode_t"

"$PY_MESH" code/mesh_eval/eval_cd.py --gt gt/lego_gt.ply --transforms "$LEGO/transforms_test.json" \
  --mode author --N 250000 --pred $PREDS | tee results_cd/lego_threshold_sweep.txt
"$PY_MESH" code/mesh_eval/plot_threshold_sweep.py results_cd/lego_threshold_sweep.txt figures/chamfer_vs_threshold.png
echo JOB_DONE
