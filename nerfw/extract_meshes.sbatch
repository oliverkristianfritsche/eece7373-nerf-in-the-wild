#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --job-name=extract_meshes
#SBATCH --output=logs/%x.%j.out
#
# Marching-cubes meshes from NeRF-W repo checkpoints (static density of the fine model).
# CPU only: a 512^3 grid takes about 5 minutes on 8 cores, so it does not wait for a GPU.
#
# Output: meshes/<name>_N<grid>_s<threshold>_{raw,largest}.ply, in dataset world coordinates.
# Checkpoints that do not exist yet (e.g. runs that have not finished) are skipped.
#
# Density thresholds: nerf2mesh extracts its coarse mesh at density 10 in a frame scaled by
# 0.8, i.e. 8 in world units; 10 and 20 bracket the plausible choices for this model.
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$ROOT/meshes"
cd "$ROOT"

GRID=${GRID:-512}
ex () {  # name, checkpoint, flags
  if [ ! -f "$2" ]; then echo "skip $1: no checkpoint $2"; return; fi
  if ls "meshes/$1_N${GRID}_s"*_largest.ply >/dev/null 2>&1; then echo "skip $1: meshes exist"; return; fi
  echo "=== $1 (grid $GRID) ==="
  "$PY_NERFW" code/nerfw/extract_mesh.py --repo "$NERF_PL" --ckpt_path "$2" $3 \
    --N_grid "$GRID" --sigma_threshold 10 20 --out_prefix "meshes/$1"
}
# our own training runs (nerfw/submit_lego_runs.sh)
ex trained_nerf_orig      "runs/ckpts/nerf_orig/epoch=19.ckpt"   ""
ex trained_nerfw_all      "runs/ckpts/nerfw_all/epoch=19.ckpt"   "--encode_a --encode_t"
ex trained_nerf_all       "runs/ckpts/nerf_all/epoch=19.ckpt"    ""
ex trained_nerfa_all      "runs/ckpts/nerfa_all/epoch=19.ckpt"   "--encode_a"
ex trained_nerfu_all      "runs/ckpts/nerfu_all/epoch=19.ckpt"   "--encode_t"
# repetitions with other random initialisations (SEEDS in nerfw/submit_lego_runs.sh)
for s in 2 3; do
  ex trained_nerf_orig_s$s  "runs/ckpts/nerf_orig_s$s/epoch=19.ckpt"  ""
  ex trained_nerf_all_s$s   "runs/ckpts/nerf_all_s$s/epoch=19.ckpt"   ""
  ex trained_nerfw_all_s$s  "runs/ckpts/nerfw_all_s$s/epoch=19.ckpt"  "--encode_a --encode_t"
done
# checkpoints released by the repo author
ex pretrained_nerfw_all   "pretrained/nerfw_all/epoch.19.ckpt"   "--encode_a --encode_t"
ex pretrained_nerfu_occ   "pretrained/nerfu_occ/epoch.19.ckpt"   "--encode_t"
ex pretrained_nerfa_color "pretrained/nerfa_color/epoch.19.ckpt" "--encode_a"
ls -la meshes | grep -E "\.ply$" | awk '{print $5, $NF}'
echo JOB_DONE
