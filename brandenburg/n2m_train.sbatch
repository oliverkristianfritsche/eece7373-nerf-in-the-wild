#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=n2m_brandenburg
#SBATCH --output=logs/%x.%j.out
#
# nerf2mesh on the Phototourism Brandenburg Gate scene, for a qualitative comparison with the
# NeRF-W mesh. nerf2mesh has no appearance embedding and no transient model, so the changing
# lighting and the tourists of this photo collection are expected to produce artifacts.
#
# Data: nerf2mesh_runs/brandenburg_data from n2m_prepare_data.sbatch (NeRF-W training split,
# 480x320). Options: the README's recommendation for outdoor COLMAP scenes, with these changes:
#   no --enable_cam_center  the photographs are taken from one side, so the scene is centred on
#                           the sparse points (README advice for forward-facing captures)
#   --scale                 from n2m_frame.json: the gate fills the unit cube (README tip)
#   no --downscale          the images are already small
#   --mcubes_reso 256       marching-cubes grid of the stage-0 mesh, default 512. At 512 the
#                           noisy density of this scene gives more than 2^24 triangles, and the
#                           mesh export of nerf2mesh then stops with "index out of bounds" in its
#                           visibility test (nvdiffrast encodes triangle ids above 2^24
#                           differently, nerf2mesh does not decode them). Training is unaffected.
# Stage 1 uses the README's --iters 10000 --lambda_normal 1e-3.
#
# Afterwards n2m_export_render.sbatch copies the meshes into the nerf_pl frame and renders them.
#
#   cd <project root> && sbatch code/brandenburg/n2m_train.sbatch
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
source "$CODE/nerf2mesh/n2m_env.sh"

# RUN selects the training images:
#   photos (default)  the photographs                    -> workspace nerf2mesh_runs/brandenburg
#   nerfw             the same views re-rendered from NeRF-W with one appearance and no
#                     transient objects (nerfw_render_clean.sbatch)
#                                                         -> workspace nerf2mesh_runs/brandenburg_on_nerfw
case "${RUN:-photos}" in
  photos) DATA=$ROOT/nerf2mesh_runs/brandenburg_data;       WS=$ROOT/nerf2mesh_runs/brandenburg;          NAME=nerf2mesh ;;
  nerfw)  DATA=$ROOT/nerf2mesh_runs/brandenburg_data_nerfw; WS=$ROOT/nerf2mesh_runs/brandenburg_on_nerfw; NAME=nerf2mesh_on_nerfw ;;
  *) echo "unknown RUN=$RUN" >&2; exit 1 ;;
esac
SCALE=$("$PY_N2M" -c "import json, sys; print(json.load(open(sys.argv[1]))['scale'])" "$DATA/n2m_frame.json")
mkdir -p "$WS"
cd "$ROOT/nerf2mesh_runs"

echo "host=$(hostname) job=$SLURM_JOB_ID RUN=${RUN:-photos} scale=$SCALE"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
grep nerf2mesh "$CODE/DEPLOYED_VERSIONS" || true

COMMON="-O --data_format colmap --bound 16 --enable_cam_near_far --scale $SCALE"
n2m() {
  echo "+ main.py $DATA/ --workspace $WS/ $COMMON $*"
  "$PY_N2M" "$NERF2MESH/main.py" "$DATA/" --workspace "$WS/" $COMMON "$@"
}
if [ ! -f "$WS/stage0.done" ]; then
  echo "=== stage 0"
  T0=$(date +%s)
  n2m --stage 0 --lambda_entropy 1e-3 --clean_min_f 16 --clean_min_d 10 --lambda_tv 2e-8 \
      --visibility_mask_dilation 50 --mcubes_reso 256
  echo "stage 0 wall time $(( ($(date +%s) - T0) / 60 )) min"
  touch "$WS/stage0.done"
fi
if [ ! -f "$WS/stage1.done" ]; then
  echo "=== stage 1"
  T0=$(date +%s)
  rm -rf "$WS/mesh_stage1" "$WS"/mesh_stage0/mesh_*_updated.ply "$WS"/checkpoints/ngp_stage1*
  n2m --stage 1 --iters 10000 --lambda_normal 1e-3
  echo "stage 1 wall time $(( ($(date +%s) - T0) / 60 )) min"
  touch "$WS/stage1.done"
fi
echo "=== validation PSNR (every 8th training image, held out by nerf2mesh)"
grep -E "^(PSNR|LPIPS)" "$WS"/log_ngp_stage*.txt | tail -n 8
ls -la "$WS/mesh_stage0" "$WS/mesh_stage1" "$WS/results"
echo "JOB_DONE"
