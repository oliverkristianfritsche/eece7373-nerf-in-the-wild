#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=d[4052-4055]
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --job-name=bg_nerfw_clean
#SBATCH --output=logs/%x.%j.out
#
# "NeRF-W cleans, nerf2mesh meshes", step 1: re-render the training views of the Brandenburg
# Gate from the released NeRF-W checkpoint with one fixed appearance and no transient objects
# (see nerfw_render_clean.py). The result, nerf2mesh_runs/brandenburg_data_nerfw, is a drop-in
# replacement for the photographs in nerf2mesh_runs/brandenburg_data; train nerf2mesh on it with
#   sbatch --export=ALL,RUN=nerfw code/brandenburg/n2m_train.sbatch
#
# Needs nerf2mesh_runs/brandenburg_data (brandenburg/n2m_prepare_data.sbatch).
# Optional: SHARD / N_SHARDS to split the 760 views over several jobs (views that exist are
# skipped, so a job can also simply be submitted again), LIMIT to render only a few for a test.
#   sbatch --export=ALL,SHARD=0,N_SHARDS=2 code/brandenburg/nerfw_render_clean.sbatch
#   sbatch --export=ALL,SHARD=1,N_SHARDS=2 code/brandenburg/nerfw_render_clean.sbatch
# Cluster-specific: the excluded nodes are H200 GPUs, too new for torch 1.7.1.
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
cd "$ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cat "$CODE/DEPLOYED_VERSIONS"

"$PY_NERFW" code/brandenburg/nerfw_render_clean.py --repo "$NERF_PL" --root_dir "$BRANDENBURG" \
  --data nerf2mesh_runs/brandenburg_data --out "nerf2mesh_runs/${OUT_NAME:-brandenburg_data_nerfw}" \
  --ckpt "${CKPT:-pretrained/nerfw_branden/scale2_epoch.29.ckpt}" \
  --shard "${SHARD:-0}" --n_shards "${N_SHARDS:-1}" --limit "${LIMIT:-0}"
echo JOB_DONE
