#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=eval_cd
#SBATCH --output=logs/%x.%j.out
#
# Chamfer distance of every mesh in mesh_eval/lego_meshes.txt against gt/lego_gt.ply,
# with the nerf2mesh author's protocol (see mesh_eval/eval_cd.py).
#
# Two settings are written to results_cd/:
#   author, N=250000    the setting that reproduces the nerf2mesh paper's Table 1
#                       (published lego mesh: 5.80e-3 here, 5.85e-3 in the paper)
#   exact,  N=2500000   geometrically exact visibility and the point count the paper's
#                       text states; Chamfer values are lower because the sampling is denser
# Always quote N with a Chamfer number: the metric depends on it.
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
cd "$ROOT"
mkdir -p results_cd

PREDS=""
while read -r line; do
  line=${line%%#*}; line=$(echo "$line" | xargs)
  [ -z "$line" ] && continue
  if [ -f "${line%%:*}" ]; then PREDS="$PREDS $line"; else echo "skip (missing): $line"; fi
done < "$CODE/mesh_eval/lego_meshes.txt"

for cfg in "author 250000" "exact 2500000"; do
  set -- $cfg
  echo "=================== mode $1 N $2 ==================="
  "$PY_MESH" code/mesh_eval/eval_cd.py --gt gt/lego_gt.ply \
    --transforms "$LEGO/transforms_test.json" --mode "$1" --N "$2" --pred $PREDS \
    | tee "results_cd/lego_cd_$1_N$2.txt"
done
echo JOB_DONE
