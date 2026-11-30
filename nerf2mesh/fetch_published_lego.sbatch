#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=fetch_n2m_lego
#SBATCH --output=logs/%x.%j.out
#
# Download the lego result published by the nerf2mesh authors (final stage-1 mesh with its
# textures) from https://huggingface.co/ashawkey/nerf2mesh. It is the reference mesh used to
# validate the Chamfer protocol: mesh_eval/eval_cd.py gives 5.80e-3 for it at N=250000,
# the paper's Table 1 says 5.85e-3. The mesh lives in a frame scaled by 0.8.
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
mkdir -p "$ROOT/nerf2mesh_pretrained/lego"
cd "$ROOT/nerf2mesh_pretrained/lego"
for f in mesh_0.obj mesh_0.mtl feat0_0.png feat1_0.png mlp.json; do
  [ -s "$f" ] || curl -sSL --retry 3 -o "$f" \
    "https://huggingface.co/ashawkey/nerf2mesh/resolve/main/scenes/lego/$f"
done
ls -la; sha256sum mesh_0.obj
echo JOB_DONE
