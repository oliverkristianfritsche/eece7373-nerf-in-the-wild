#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --job-name=make_figures
#SBATCH --output=logs/%x.%j.out
#
# Assemble the figures used in the README and the slides into figures/:
#   perturbation_examples.png        what the perturbed lego training images look like
#   lego_mesh_comparison.png         ground truth and meshes from the same test cameras
#   brandenburg_nerfw_comparison.png photographs and the NeRF-W mesh from the same cameras
#   brandenburg_comparison.png       the same with the nerf2mesh mesh as a third column
# Needs the outputs of mesh_eval/render_lego.sbatch and brandenburg/nerfw_mesh.sbatch;
# a figure whose inputs are missing is skipped.
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
cd "$ROOT"
mkdir -p figures

"$PY_NERFW" code/nerfw/show_perturbations.py --repo "$NERF_PL" --root_dir "$LEGO" \
  --out figures/perturbation_examples.png --frames 1 2

# lego: one column per method; columns whose renders do not exist yet are left out
COLS=("photo=Test image" "lego_gt=Ground truth")
add () { [ -f "renders_lego/$1_frame000.png" ] && COLS+=("$1=$2") || echo "no renders for $1"; }
add lego_800_mesh_stage1                  "nerf2mesh, 800 px"
add lego_200_mesh_stage1                  "nerf2mesh, 200 px"
add trained_nerf_orig_N512_s20_largest    "NeRF, clean, 200 px"
add trained_nerfw_all_N512_s20_largest    "NeRF-W, perturbed, 200 px"
add trained_nerf_all_N512_s20_raw         "NeRF, perturbed, 200 px"
"$PY_MESH" code/mesh_eval/make_figure.py --dir renders_lego --out figures/lego_mesh_comparison.png \
  --rows frame000 frame055 frame120 --cols "${COLS[@]}" --cell 380 380

# the same without the nerf2mesh columns (NeRF-W repository models only), for the slides
if [ -f renders_lego/trained_nerf_all_N512_s20_raw_frame000.png ]; then
  "$PY_MESH" code/mesh_eval/make_figure.py --dir renders_lego --out figures/lego_mesh_comparison_nerf_only.png \
    --rows frame000 frame055 frame120 --cell 400 400 \
    --cols "photo=Test image" "lego_gt=Ground truth" "trained_nerf_orig_N512_s20_largest=NeRF, clean images" \
           "trained_nerfw_all_N512_s20_largest=NeRF-W, perturbed images" "trained_nerf_all_N512_s20_raw=NeRF, perturbed images"
fi

# every mesh from the NeRF-W repository's models side by side: our three runs and the three
# checkpoints released by the repository author
if [ -f renders_lego/pretrained_nerfa_color_N512_s20_largest_frame000.png ]; then
  "$PY_MESH" code/mesh_eval/make_figure.py --dir renders_lego --out figures/lego_mesh_comparison_all_nerf.png \
    --rows frame000 frame055 frame120 --cell 330 330 \
    --cols "photo=Test image" "lego_gt=Ground truth" \
           "trained_nerf_orig_N512_s20_largest=NeRF, clean (ours)" \
           "trained_nerf_all_N512_s20_raw=NeRF, color+occl. (ours)" \
           "pretrained_nerfa_color_N512_s20_largest=NeRF-A, color (released)" \
           "pretrained_nerfu_occ_N512_s20_largest=NeRF-U, occl. (released)" \
           "trained_nerfw_all_N512_s20_largest=NeRF-W, color+occl. (ours)" \
           "pretrained_nerfw_all_N512_s20_largest=NeRF-W, color+occl. (released)"
fi

if [ -d brandenburg_out/renders ]; then
  mkdir -p brandenburg_out/fig
  for f in brandenburg_out/photos/*.jpg; do
    b=$(basename "${f%.jpg}")
    r="brandenburg_out/renders/nerfw_scale2_s20_$b.png"
    if [ ! -f "$r" ]; then continue; fi     # photos/ can hold more cameras than were rendered
    cp "$f" "brandenburg_out/fig/photo_$b.jpg"
    cp "$r" "brandenburg_out/fig/nerfw_$b.png"
    n2m="brandenburg_out/renders/nerf2mesh_stage1_$b.png"   # from brandenburg/n2m_export_render.sbatch
    if [ -f "$n2m" ]; then cp "$n2m" "brandenburg_out/fig/nerf2mesh_$b.png"; fi
    n2w="brandenburg_out/renders/nerf2mesh_on_nerfw_stage1_$b.png"   # nerf2mesh trained on NeRF-W renders
    if [ -f "$n2w" ]; then cp "$n2w" "brandenburg_out/fig/n2monnerfw_$b.png"; fi
  done
  if [ -f brandenburg_out/fig/nerf2mesh_85001381_5684151343.png ]; then
    BCOLS=("photo=Photograph (held out)" "nerfw=NeRF-W + marching cubes" "nerf2mesh=nerf2mesh on the photos")
    CELL="560 380"
    if [ -f brandenburg_out/fig/n2monnerfw_85001381_5684151343.png ]; then
      BCOLS+=("n2monnerfw=nerf2mesh on NeRF-W renders"); CELL="480 330"
    fi
    "$PY_MESH" code/mesh_eval/make_figure.py --dir brandenburg_out/fig \
      --out figures/brandenburg_comparison.png \
      --rows 85001381_5684151343 84113133_8624314215 87789955_4151176666 \
      --cols "${BCOLS[@]}" --cell $CELL
  fi
  "$PY_MESH" code/mesh_eval/make_figure.py --dir brandenburg_out/fig \
    --out figures/brandenburg_nerfw_comparison.png \
    --rows 85001381_5684151343 84113133_8624314215 87789955_4151176666 \
    --cols "photo=Photograph (held-out test image)" "nerfw=NeRF-W mesh, same camera" --cell 640 430
fi
ls -la figures
echo JOB_DONE
