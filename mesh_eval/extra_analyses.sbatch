#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --job-name=extra_analyses
#SBATCH --output=logs/%x.%j.out
#
# Two small analyses of the lego models, CPU only, from files that already exist:
#   results_cd/lego_image_metrics.txt       SSIM (and PSNR) of the saved test renders
#   results_cd/lego_density_at_surface.txt  the density each model reaches at the true surface,
#                                           which explains the threshold sweep
# Runs that do not exist yet are skipped.
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd "$ROOT"
mkdir -p results_cd anim_tmp
RUNS="nerf_orig nerf_all nerfa_all nerfu_all nerfw_all nerf_orig_s2 nerf_all_s2 nerfw_all_s2"

"$PY_MESH" -c "import skimage" 2>/dev/null || "$PY_MESH" -m pip install -q scikit-image==0.25.2
"$PY_MESH" code/mesh_eval/image_metrics.py --root . --runs $RUNS --out results_cd/lego_image_metrics.txt

# camera-visible points of the ground truth (same ray casting as the Chamfer evaluation)
"$PY_MESH" - <<'EOF'
import json, sys
import numpy as np, trimesh
sys.path.insert(0, 'code/mesh_eval')
from eval_cd import sample_surface
tf = json.load(open('data/nerf_synthetic/lego/transforms_test.json'))
poses = np.stack([np.array(f['transform_matrix'], dtype=np.float32) for f in tf['frames']])
fl = 800 / (2 * np.tan(tf['camera_angle_x'] / 2))
gt = trimesh.load('gt/lego_gt.ply', force='mesh', process=False)
pts, _, _ = sample_surface(gt, poses, (fl, fl, 400.0, 400.0), 800, 800, 200000, 'exact', np.random.default_rng(0))
np.save('anim_tmp/gt_visible_points.npy', pts.astype(np.float32)); print('visible points', pts.shape)
EOF
MODELS=""
for r in $RUNS; do MODELS="$MODELS $r=runs/ckpts/$r/epoch=19.ckpt"; done
"$PY_NERFW" code/mesh_eval/density_at_surface.py --repo "$NERF_PL" --gt gt/lego_gt.ply \
  --points anim_tmp/gt_visible_points.npy --models $MODELS --out results_cd/lego_density_at_surface.txt
echo JOB_DONE
