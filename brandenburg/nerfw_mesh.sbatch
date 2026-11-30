#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=bg_nerfw_mesh
#SBATCH --output=logs/%x.%j.out
#
# Mesh of the Brandenburg Gate from a NeRF-W checkpoint released by the nerf_pl author
# (no training): marching cubes over the STATIC density, so transient objects (people,
# cars) that NeRF-W assigned to its transient head are left out by construction.
#
#   CKPT   which released checkpoint (default: the one trained on 2x-downscaled images)
#   GRID   grid resolution per axis (default 512)
#
# The bounds come from brandenburg/scene_info.py (robust box of the COLMAP points in the
# repo's rescaled frame). Outputs go to brandenburg_out/.
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd "$ROOT"
OUT=brandenburg_out
CKPT=${CKPT:-pretrained/nerfw_branden/scale2_epoch.29.ckpt}
GRID=${GRID:-512}
NAME=nerfw_$(basename "$CKPT" | cut -d_ -f1)
mkdir -p "$OUT"

"$PY_NERFW" code/brandenburg/scene_info.py --repo "$NERF_PL" --root_dir "$BRANDENBURG" \
  --out "$OUT/scene_info.json" --ckpt "$CKPT" --lo 1 --hi 98 --pad 0.2

read -r X0 Y0 Z0 X1 Y1 Z1 <<< "$("$PY_NERFW" -c "
import json; d = json.load(open('$OUT/scene_info.json'))
print(*d['bbox_min'], *d['bbox_max'])")"
echo "bounds x[$X0,$X1] y[$Y0,$Y1] z[$Z0,$Z1]"

# The two released Brandenburg checkpoints differ in the number of xyz frequencies (the
# 8x one uses 15, the 2x one 10), so read it from the first layer: inputs = 3 + 6 * N.
NEMB=$("$PY_NERFW" -c "
import torch; sd = torch.load('$CKPT', map_location='cpu')['state_dict']
print((sd['nerf_fine.xyz_encoding_1.0.weight'].shape[1] - 3) // 6)")
echo "xyz frequencies in checkpoint: $NEMB"
"$PY_NERFW" code/nerfw/extract_mesh.py --repo "$NERF_PL" --ckpt_path "$CKPT" \
  --N_emb_xyz "$NEMB" --encode_a --encode_t \
  --N_grid "$GRID" --x_range "$X0" "$X1" --y_range "$Y0" "$Y1" --z_range "$Z0" "$Z1" \
  --sigma_threshold 10 20 50 --out_prefix "$OUT/$NAME"

"$PY_MESH" code/mesh_eval/preview_mesh.py "$OUT/preview_$NAME.png" \
  "$OUT/${NAME}_N${GRID}_s10_largest.ply" "$OUT/${NAME}_N${GRID}_s20_largest.ply" \
  "$OUT/${NAME}_N${GRID}_s50_largest.ply" "$OUT/${NAME}_N${GRID}_s20_raw.ply"

# Same-viewpoint renders: the mesh seen from the cameras of real photographs, plus the photos.
mkdir -p "$OUT/renders" "$OUT/photos"
for thr in 20 50; do
  "$PY_MESH" code/mesh_eval/render_mesh.py --mesh "$OUT/${NAME}_N${GRID}_s${thr}_largest.ply"     --cameras "$OUT/cameras.json" --out_dir "$OUT/renders" --prefix "${NAME}_s${thr}_"
done
"$PY_MESH" -c "
import json, shutil
for c in json.load(open('$OUT/cameras.json')):
    shutil.copy('$BRANDENBURG/dense/images/' + c['file'], '$OUT/photos/' + c['file'])"
ls "$OUT/renders" "$OUT/photos"
echo JOB_DONE
