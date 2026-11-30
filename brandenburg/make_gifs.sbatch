#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=bg_gifs
#SBATCH --output=logs/%x.%j.out
#
# Animated views of the Brandenburg Gate mesh from NeRF-W, into figures/ (brandenburg/make_gifs.py):
# brandenburg_wipe.gif, _arc.gif, _viewpoints.gif, _cameras.gif and _thresholds.gif.
# CPU only. Needs the NeRF-W mesh (brandenburg/nerfw_mesh.sbatch).
# The sixth animation, the appearance sweep, needs a GPU: brandenburg/appearance_sweep.sbatch.
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd "$ROOT"
OUT=brandenburg_out
CKPT=${CKPT:-pretrained/nerfw_branden/scale2_epoch.29.ckpt}
MESH=$OUT/nerfw_scale2_N512_s20_largest.ply
mkdir -p anim_tmp/bg_views anim_tmp/bg_arc anim_tmp/bg_thr "$OUT/photos" "$OUT/sweep"

# cameras of all ten held-out photographs (same box settings as nerfw_mesh.sbatch)
"$PY_NERFW" code/brandenburg/scene_info.py --repo "$NERF_PL" --root_dir "$BRANDENBURG" \
  --out "$OUT/scene_info.json" --lo 1 --hi 98 --pad 0.2 --n_cameras 10 | tail -1
"$PY_MESH" -c "
import json, shutil
for c in json.load(open('$OUT/cameras.json')):
    shutil.copy('$BRANDENBURG/dense/images/' + c['file'], '$OUT/photos/' + c['file'])"

echo "=== views from the real cameras"
"$PY_MESH" code/mesh_eval/render_mesh.py --mesh "$MESH" --cameras "$OUT/cameras.json" \
  --out_dir anim_tmp/bg_views --prefix mesh_ --max_side 480 | tail -1

echo "=== arc"
"$PY_MESH" code/brandenburg/make_gifs.py arc --root . --mesh "$MESH"
"$PY_MESH" code/mesh_eval/render_mesh.py --mesh "$MESH" --cameras anim_tmp/bg_arc.json \
  --out_dir anim_tmp/bg_arc --prefix arc_ --max_side 480 | tail -1

echo "=== density threshold sweep"
THRESHOLDS=${THRESHOLDS:-"5 10 20 35 60 100 160"}
GRID=${GRID:-320}
read -r X0 Y0 Z0 X1 Y1 Z1 <<< "$("$PY_NERFW" -c "
import json; d = json.load(open('$OUT/scene_info.json'))
print(*d['bbox_min'], *d['bbox_max'])")"
NEMB=$("$PY_NERFW" -c "
import torch; sd = torch.load('$CKPT', map_location='cpu')['state_dict']
print((sd['nerf_fine.xyz_encoding_1.0.weight'].shape[1] - 3) // 6)")
"$PY_NERFW" code/nerfw/extract_mesh.py --repo "$NERF_PL" --ckpt_path "$CKPT" \
  --N_emb_xyz "$NEMB" --encode_a --encode_t \
  --N_grid "$GRID" --x_range "$X0" "$X1" --y_range "$Y0" "$Y1" --z_range "$Z0" "$Z1" \
  --sigma_threshold $THRESHOLDS --out_prefix "$OUT/sweep/nerfw_scale2" | grep -E "^thr|sigma grid"
for t in $THRESHOLDS; do
  "$PY_MESH" code/mesh_eval/render_mesh.py --mesh "$OUT/sweep/nerfw_scale2_N${GRID}_s${t}_largest.ply" \
    --cameras anim_tmp/bg_front.json --out_dir anim_tmp/bg_thr --prefix "thr${t}_" --max_side 480 | tail -1
done

echo "=== compose"
"$PY_MESH" code/brandenburg/make_gifs.py compose --root . --mesh "$MESH"
ls -la figures | grep brandenburg
echo JOB_DONE
