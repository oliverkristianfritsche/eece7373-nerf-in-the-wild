#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=color_meshes
#SBATCH --output=logs/%x.%j.out
#
# Coloured meshes: every vertex gets the static colour its own radiance field predicts there
# (nerfw/color_mesh.py). The geometry is the evaluated mesh, unchanged. Lego meshes use the
# appearance of training image 0, the one image the perturbations leave untouched; the Brandenburg
# mesh uses the appearance of the repository demo's image, and is also re-coloured under a
# sequence of appearances ("one mesh, many appearances").
# CPU only. Output: meshes/colored/*.ply, brandenburg_out/nerfw_scale2_colored.ply, and the
# figures and GIFs listed in mesh_eval/make_colored_gifs.py.
# Needs the lego meshes (nerfw/extract_meshes.sbatch) and, for the Brandenburg part,
# brandenburg/nerfw_mesh.sbatch and brandenburg/make_gifs.sbatch (camera paths).
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd "$ROOT"
STEP=${STEP:-3}
FRAMES=$(seq -s ' ' 0 "$STEP" 199)
mkdir -p meshes/colored anim_tmp/lego_col

lego () {  # run name
  local ck="runs/ckpts/$1/epoch=19.ckpt" m="meshes/trained_$1_N512_s20_largest.ply"
  [ "$1" = nerf_all ] && m="meshes/trained_$1_N512_s20_raw.ply"      # as in the grey figures
  if [ ! -f "$ck" ] || [ ! -f "$m" ]; then echo "skip $1"; return; fi
  echo "=== lego $1"
  "$PY_NERFW" code/nerfw/color_mesh.py --repo "$NERF_PL" --ckpt "$ck" --mesh "$m" \
    --appearance_id 0 --out "meshes/colored/$1.ply" | tail -1
  "$PY_MESH" code/mesh_eval/render_mesh.py --mesh "meshes/colored/$1.ply" --color \
    --transforms "$LEGO/transforms_test.json" --frames $FRAMES \
    --out_dir anim_tmp/lego_col --prefix "$1_" --max_side 360 | tail -1
}
for r in nerf_orig nerf_all nerfa_all nerfu_all nerfw_all; do lego "$r"; done

BG=brandenburg_out
if [ -f "$BG/nerfw_scale2_N512_s20_largest.ply" ]; then
  CKPT=${CKPT:-pretrained/nerfw_branden/scale2_epoch.29.ckpt}
  echo "=== Brandenburg, one appearance"
  "$PY_NERFW" code/nerfw/color_mesh.py --repo "$NERF_PL" --ckpt "$CKPT" \
    --mesh "$BG/nerfw_scale2_N512_s20_largest.ply" --appearance_id 1123 --out "$BG/nerfw_scale2_colored.ply" | tail -1
  "$PY_MESH" code/mesh_eval/render_mesh.py --mesh "$BG/nerfw_scale2_colored.ply" --color \
    --cameras "$BG/cameras.json" --out_dir "$BG/renders" --prefix nerfw_colored_ --max_side 800 | tail -1
  if [ -f anim_tmp/bg_arc.json ]; then
    "$PY_MESH" code/mesh_eval/render_mesh.py --mesh "$BG/nerfw_scale2_colored.ply" --color \
      --cameras anim_tmp/bg_arc.json --out_dir anim_tmp/bg_col_arc --prefix arc_ --max_side 480 | tail -1
  fi
  if [ -f anim_tmp/bg_front.json ]; then
    echo "=== Brandenburg, appearance sweep on the mesh"
    # the appearances the rendering sweep picked (brandenburg/appearance_sweep.sbatch):
    # demo image, a dark, a median and a bright training photograph
    rm -rf anim_tmp/bg_relight anim_tmp/bg_relight_colors; mkdir -p anim_tmp/bg_relight
    "$PY_NERFW" code/nerfw/color_mesh.py --repo "$NERF_PL" --ckpt "$CKPT" \
      --mesh "$BG/nerfw_scale2_N512_s20_largest.ply" --sweep_ids ${SWEEP_IDS:-1123 36 980 935 1123} \
      --steps 8 --npy_dir anim_tmp/bg_relight_colors | tail -1
    for f in anim_tmp/bg_relight_colors/colors_*.npy; do
      k=$(basename "$f" .npy)
      "$PY_MESH" code/mesh_eval/render_mesh.py --mesh "$BG/nerfw_scale2_N512_s20_largest.ply" \
        --vertex_colors "$f" --cameras anim_tmp/bg_front.json --out_dir anim_tmp/bg_relight \
        --prefix "${k}_" --max_side 480 >/dev/null
    done
    ls anim_tmp/bg_relight | wc -l
  fi
fi

"$PY_MESH" code/mesh_eval/make_colored_gifs.py --root . --step "$STEP"
ls -la meshes/colored figures | grep -E "colored|relight"
echo JOB_DONE
