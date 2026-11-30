#!/bin/bash
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --exclude=d[4052-4055]
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --job-name=bg_test_psnr
#SBATCH --output=logs/%x.%j.out
#
# Quantitative result on the Brandenburg Gate: PSNR of the released NeRF-W checkpoint on the ten
# held-out photographs with the paper's protocol (appearance embedding fitted on the left half
# of each test image, error measured on the right half). See brandenburg/nerfw_eval_test.py.
# Output: brandenburg_out/test_eval/test_psnr.txt and photo|render pairs.
# Cluster-specific: the excluded nodes are H200 GPUs, too new for torch 1.7.1.
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
cd "$ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY_NERFW" code/brandenburg/nerfw_eval_test.py --repo "$NERF_PL" --root_dir "$BRANDENBURG" \
  --ckpt "${CKPT:-pretrained/nerfw_branden/scale2_epoch.29.ckpt}" --img_downscale "${DOWNSCALE:-2}" \
  --steps "${STEPS:-300}" --train_check "${TRAIN_CHECK:-0}" --out "brandenburg_out/${OUT_NAME:-test_eval}"
echo JOB_DONE
