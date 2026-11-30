#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x.%j.out
#
# Train nerf2mesh (ashawkey/nerf2mesh with the one-line nerf2mesh_blender_mask.patch) on
# NeRF-synthetic lego and evaluate it on the 200-image test split. Both stages use the commands
# of the nerf2mesh README:
#   stage 0  NeRF volume; exports a coarse mesh   <workspace>/mesh_stage0/mesh_0.ply
#   stage 1  textured surface mesh, rasterized;   <workspace>/mesh_stage1/mesh_0.obj
#
# Usage (from the project root):
#   sbatch --job-name=n2m_lego_800 --export=ALL,EXP=lego_800,DOWNSCALE=1 code/nerf2mesh/train_eval.sbatch
#   sbatch --job-name=n2m_lego_200 --export=ALL,EXP=lego_200,DOWNSCALE=4 code/nerf2mesh/train_eval.sbatch
#     EXP        name of the run; the workspace is nerf2mesh_runs/$EXP
#     DOWNSCALE  1 = 800x800 images (README setting), 4 = 200x200 (resolution of the NeRF-W runs).
#                nerf2mesh resizes train, val and test images alike (cv2.INTER_AREA).
#
# Test PSNR is written to nerf2mesh_runs/psnr_$EXP.txt, two numbers per stage:
#   train_end  the evaluation main.py runs on the test split at the end of the training command
#              (stage 0: weights averaged by the EMA that nerf2mesh keeps during training)
#   test_mode  a separate `main.py ... --test --test_no_mesh` run, which loads the last checkpoint
#              (stage 0: the raw weights, without EMA) and evaluates the test split again
# Both evaluate at the training resolution of the run, against a white background, and report
# the mean over the 200 images of the per-image PSNR.
#
# A finished stage is skipped when the job is submitted again. An interrupted stage 0 continues
# from its last checkpoint (nerf2mesh default --ckpt latest); an interrupted stage 1 starts
# again from the stage-0 result.
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
source "$CODE/nerf2mesh/n2m_env.sh"

EXP=${EXP:?set EXP, e.g. --export=ALL,EXP=lego_800,DOWNSCALE=1}
DOWNSCALE=${DOWNSCALE:-1}
RES=$((800 / DOWNSCALE))
WS=$ROOT/nerf2mesh_runs/$EXP
OUT=$ROOT/nerf2mesh_runs/psnr_$EXP.txt
mkdir -p "$WS"
cd "$ROOT/nerf2mesh_runs"

echo "EXP=$EXP DOWNSCALE=$DOWNSCALE (${RES}x${RES}) host=$(hostname) job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
grep nerf2mesh "$CODE/DEPLOYED_VERSIONS" || true
echo "--- working copy $NERF2MESH compared with $NERF2MESH_SRC (expected: nerf2mesh_blender_mask.patch only)"
diff -ru --strip-trailing-cr "$NERF2MESH_SRC" "$NERF2MESH" \
  -x .git -x build -x '*.egg-info' -x __pycache__ || true
echo "---"

# Before training: compile (first job on this GPU model only) and try nvdiffrast. Stage 0's mesh
# export and all of stage 1 need its OpenGL (EGL) rasterizer; fail now if this node cannot
# create one. 8192 is the size stage 1 rasterizes the texture atlas at (--texture_size 4096
# times --ssaa 2).
"$PY_N2M" - <<'EOF'
import torch, nvdiffrast.torch as dr
ctx = dr.RasterizeGLContext(output_db=False)
pos = torch.tensor([[[-1, -1, 0, 1], [1, -1, 0, 1], [-1, 1, 0, 1]]], dtype=torch.float32, device="cuda")
tri = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda")
rast, _ = dr.rasterize(ctx, pos, tri, (8192, 8192))
covered = (rast[..., 3] > 0).float().mean().item()
attr, _ = dr.interpolate(torch.ones(1, 3, 1, device="cuda"), rast, tri)   # uses the CUDA plugin
inside = attr[rast[..., 3] > 0].mean().item()
print(f"preflight: torch {torch.__version__}, nvdiffrast plugins ok, OpenGL rasterizer 8192x8192 "
      f"coverage {covered:.3f} (expected 0.5), interpolated attribute {inside:.3f} (expected 1)")
assert abs(covered - 0.5) < 0.01 and abs(inside - 1) < 1e-3
EOF

# README command line; "$@" adds the stage-specific arguments.
COMMON="-O --bound 1 --scale 0.8 --dt_gamma 0"
if [ "$DOWNSCALE" != 1 ]; then COMMON="$COMMON --downscale $DOWNSCALE"; fi
n2m() {
  echo "+ main.py $LEGO/ --workspace $WS/ $COMMON $*"
  "$PY_N2M" "$NERF2MESH/main.py" "$LEGO/" --workspace "$WS/" $COMMON "$@"
}
# last PSNR / LPIPS that nerf2mesh wrote to the log file of a stage
last_metrics() { grep -E "^(PSNR|LPIPS)" "$WS/log_ngp_stage$1.txt" | tail -2 | tr '\n' ' '; }
record() {  # record <stage> <label>
  echo "$EXP stage$1 test_split=200 images ${RES}x${RES} $2: $(last_metrics "$1")" | tee -a "$WS/psnr_stage$1.txt"
}

for STAGE in 0 1; do
  if [ -f "$WS/stage$STAGE.done" ]; then echo "=== stage $STAGE already done"; continue; fi
  rm -f "$WS/psnr_stage$STAGE.txt"
  T0=$(date +%s)
  if [ "$STAGE" = 0 ]; then
    echo "=== stage 0: train"
    n2m --stage 0 --lambda_tv 1e-8
  else
    echo "=== stage 1: train"
    # leftovers of an interrupted stage-1 run (the refined mesh and the saved vertex offsets
    # would not match)
    rm -rf "$WS/mesh_stage1" "$WS/mesh_stage0/mesh_0_updated.ply" "$WS"/checkpoints/ngp_stage1*
    n2m --stage 1
  fi
  T1=$(date +%s)
  record "$STAGE" "train_end"
  echo "=== stage $STAGE: test-mode evaluation"
  n2m --stage "$STAGE" --test --test_no_mesh
  record "$STAGE" "test_mode"
  echo "stage $STAGE wall time: train+export $(( (T1 - T0) / 60 )) min, test-mode evaluation $(( ($(date +%s) - T1) / 60 )) min"
  touch "$WS/stage$STAGE.done"
done

cat "$WS/psnr_stage0.txt" "$WS/psnr_stage1.txt" > "$OUT"
echo "=== $OUT"; cat "$OUT"

echo "=== meshes"
ls -la "$WS/mesh_stage0" "$WS/mesh_stage1"
"$PY_N2M" - "$WS"/mesh_stage0/*.ply <<'EOF'
import sys, trimesh
for p in sys.argv[1:]:
    m = trimesh.load(p, force="mesh", process=False)
    print(f"{p}: {len(m.vertices)} vertices, {len(m.faces)} faces, bounds {m.bounds.round(3).tolist()}")
EOF
for f in "$WS"/mesh_stage1/*.obj; do
  echo "$f: $(grep -c '^v ' "$f") vertices, $(grep -c '^vt ' "$f") texture coordinates, $(grep -c '^f ' "$f") faces"
done
echo "JOB_DONE $EXP"
