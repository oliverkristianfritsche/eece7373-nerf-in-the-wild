#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --job-name=render_lego
#SBATCH --output=logs/%x.%j.out
#
# Qualitative lego figure: the ground truth and every mesh of mesh_eval/lego_meshes.txt
# rendered from the same test cameras (headlight shading, no textures), plus the matching
# test photographs. Output: renders_lego/<mesh name>_frameNNN.png
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
cd "$ROOT"
FRAMES=${FRAMES:-"0 55 120"}
OUT=renders_lego
mkdir -p "$OUT"

render () {  # path, scale
  # unique name from the path: nerf2mesh_runs/lego_800/mesh_stage1/mesh_0.obj -> lego_800_mesh_stage1
  local name=${1%.*}
  name=${name#meshes/}; name=${name#gt/}; name=${name#nerf2mesh_runs/}
  name=${name%/mesh_0}; name=${name//\//_}
  "$PY_MESH" code/mesh_eval/render_mesh.py --mesh "$1" --scale "$2" \
    --transforms "$LEGO/transforms_test.json" --frames $FRAMES \
    --out_dir "$OUT" --prefix "${name}_" --max_side 800
}

render gt/lego_gt.ply 1
while read -r line; do
  line=${line%%#*}; line=$(echo "$line" | xargs)
  [ -z "$line" ] && continue
  path=${line%%:*}; scale=1
  case "$line" in *:*) scale=${line##*:};; esac
  if [ -f "$path" ]; then render "$path" "$scale"; else echo "skip (missing): $path"; fi
done < "$CODE/mesh_eval/lego_meshes.txt"

for k in $FRAMES; do cp "$LEGO/test/r_$k.png" "$OUT/photo_frame$(printf %03d "$k").png"; done
ls "$OUT" | wc -l
echo JOB_DONE
