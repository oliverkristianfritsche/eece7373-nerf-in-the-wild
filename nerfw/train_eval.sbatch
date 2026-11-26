#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=d[4052-4055]
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x.%j.out
#
# Train one lego experiment with kwea123/nerf_pl (branch nerfw), then evaluate it on the
# 200-image test split. Hyperparameters are the repo author's (release notes of the nerfw
# checkpoints): 200x200 images, 20 epochs, batch 1024, Adam 5e-4, cosine schedule.
#
# Usage (from the project root), normally through nerfw/submit_lego_runs.sh:
#   sbatch --job-name=nerfw_all \
#          --export=ALL,EXP=nerfw_all,PERTURB="color occ",FLAGS="--encode_a --encode_t --beta_min 0.1" \
#          code/nerfw/train_eval.sbatch
#     EXP      experiment name
#     PERTURB  "", "color", "occ" or "color occ"   (training-set perturbation)
#     FLAGS    "", "--encode_a", "--encode_t --beta_min 0.1", or both (NeRF / -A / -U / -W)
#
# Cluster-specific: the excluded nodes are H200 GPUs, which torch 1.7.1+cu110 cannot use.
# A run takes 9-12 h on a V100, longer than the 8 h limit, so the script resumes from the
# newest per-epoch checkpoint; submit it again (or chain it with --dependency) to continue.
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
mkdir -p "$ROOT/runs"
cd "$ROOT/runs"   # ckpts/, logs/ and results/ are written here, not into the cloned repo

echo "EXP=$EXP PERTURB='$PERTURB' FLAGS='$FLAGS' host=$(hostname) job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cat "$CODE/DEPLOYED_VERSIONS"

if grep -qs "Mean PSNR" "$ROOT/runs/eval_$EXP.txt"; then
  echo "already evaluated: $(cat "$ROOT/runs/eval_$EXP.txt")"; exit 0
fi

PERTURB_ARG=""
if [ -n "$PERTURB" ]; then PERTURB_ARG="--data_perturb $PERTURB"; fi

CKPT="ckpts/$EXP/epoch=19.ckpt"
# Newest per-epoch checkpoint that actually loads (a job killed at its time limit while
# saving would leave a truncated file; set it aside and fall back one epoch).
LAST=""
for c in $(ls "ckpts/$EXP"/epoch=*.ckpt 2>/dev/null | sort -t= -k2 -n -r || true); do
  if "$PY_NERFW" -c "import torch,sys; torch.load(sys.argv[1], map_location='cpu')" "$c" 2>/dev/null; then
    LAST=$c; break
  fi
  echo "unreadable checkpoint $c, setting aside"; mv "$c" "$c.bad"
done

if [ "$LAST" != "$CKPT" ]; then
  RESUME=""
  if [ -n "$LAST" ]; then RESUME="--ckpt_path $LAST"; echo "resuming from $LAST"; fi
  "$PY_NERFW" "$NERF_PL/train.py" \
    --root_dir "$LEGO" --dataset_name blender --img_wh 200 200 $PERTURB_ARG \
    --N_importance 64 --N_samples 64 --noise_std 0 $FLAGS \
    --num_epochs 20 --batch_size 1024 \
    --optimizer adam --lr 5e-4 --lr_scheduler cosine \
    --exp_name "$EXP" --refresh_every 2000 $RESUME
fi

echo "=== EVAL $EXP ==="
"$PY_NERFW" "$NERF_PL/eval.py" \
  --root_dir "$LEGO" --dataset_name blender --split test --img_wh 200 200 \
  --N_importance 64 $FLAGS \
  --ckpt_path "$CKPT" --scene_name "$EXP" | tee "$ROOT/runs/eval_$EXP.txt"
echo "JOB_DONE $EXP"
