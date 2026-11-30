#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --job-name=make_animations
#SBATCH --output=logs/%x.%j.out
#
# Animated figures for the slides, into figures/ (see mesh_eval/make_animations.py):
# lego_renders.gif, lego_meshes.gif, brandenburg_mesh.gif and nerfw_loss.png.
# Needs the three lego runs evaluated (runs/results/blender/{nerf_orig,nerf_all,nerfw_all}),
# their meshes, gt/lego_gt.ply and the Brandenburg NeRF-W mesh (brandenburg/nerfw_mesh.sbatch).
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
cd "$ROOT"
STEP=${STEP:-3}
FRAMES=$(seq -s ' ' 0 "$STEP" 199)
mkdir -p anim_tmp/lego anim_tmp/brandenburg

lego () {  # key, mesh
  "$PY_MESH" code/mesh_eval/render_mesh.py --mesh "$2" --transforms "$LEGO/transforms_test.json" \
    --frames $FRAMES --out_dir anim_tmp/lego --prefix "$1_" --max_side 260 | tail -1
}
lego gt        gt/lego_gt.ply
lego nerf_orig meshes/trained_nerf_orig_N512_s20_largest.ply
lego nerf_all  meshes/trained_nerf_all_N512_s20_raw.ply
lego nerfw_all meshes/trained_nerfw_all_N512_s20_largest.ply

"$PY_MESH" code/mesh_eval/make_animations.py path --root .
"$PY_MESH" code/mesh_eval/render_mesh.py --mesh brandenburg_out/nerfw_scale2_N512_s20_largest.ply \
  --cameras anim_tmp/brandenburg_path.json --out_dir anim_tmp/brandenburg --prefix nerfw_ --max_side 480 | tail -1

"$PY_MESH" code/mesh_eval/make_animations.py compose --root . --step "$STEP"
ls -la figures
echo JOB_DONE
