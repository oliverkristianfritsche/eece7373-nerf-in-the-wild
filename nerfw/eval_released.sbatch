#!/bin/bash
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --exclude=d[4052-4055]
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=eval_released
#SBATCH --output=logs/%x.%j.out
#
# Evaluate the three lego checkpoints released by the nerf_pl author, with the eval commands
# from the release notes. Expected test PSNR: 28.20 / 28.60 / 24.86 dB
# (we measured 28.20 / 28.50 / 24.86). No training involved; about 15 minutes on a V100.
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
mkdir -p "$ROOT/runs_pretrained"
cd "$ROOT/runs_pretrained"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run_eval () {  # name, flags
  echo "=== EVAL released $1 ==="
  "$PY_NERFW" "$NERF_PL/eval.py" \
    --root_dir "$LEGO" --dataset_name blender --split test --img_wh 200 200 \
    --N_importance 64 $2 \
    --ckpt_path "$ROOT/pretrained/$1/epoch.19.ckpt" --scene_name "pretrained_$1" \
    | tee "eval_pretrained_$1.txt"
}
run_eval nerfa_color "--encode_a"
run_eval nerfu_occ   "--encode_t --beta_min 0.1"
run_eval nerfw_all   "--encode_a --encode_t --beta_min 0.1"
echo JOB_DONE
