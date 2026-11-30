#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=fetch_brandenburg
#SBATCH --output=logs/%x.%j.out
#
# Phototourism "Brandenburg Gate" for the in-the-wild part of the project:
#   * images + COLMAP reconstruction from the Image Matching Challenge 2020 release (4.3 GB)
#   * the train/test split published with the NeRF-W paper
#   * the two NeRF-W checkpoints released by the nerf_pl author (trained on images
#     downscaled 8x and 2x), so no NeRF-W training is needed for this scene
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
mkdir -p "$ROOT/data/phototourism" "$ROOT/pretrained/nerfw_branden"

cd "$ROOT/data/phototourism"
if [ ! -d brandenburg_gate/dense/images ]; then
  curl -sSL --retry 3 -o brandenburg_gate.tar.gz \
    https://www.cs.ubc.ca/research/kmyi_data/imw2020/TrainingData/brandenburg_gate.tar.gz
  tar -xzf brandenburg_gate.tar.gz && rm -f brandenburg_gate.tar.gz
fi
# the split file goes next to the "dense" folder, as the nerf_pl README asks
[ -s brandenburg_gate/brandenburg.tsv ] || curl -sSL --retry 3 -o brandenburg_gate/brandenburg.tsv \
  https://nerf-w.github.io/data/selected_images/brandenburg.tsv
echo "images: $(ls brandenburg_gate/dense/images | wc -l)"
ls brandenburg_gate brandenburg_gate/dense brandenburg_gate/dense/sparse
head -3 brandenburg_gate/brandenburg.tsv; cut -f3 brandenburg_gate/brandenburg.tsv | sort | uniq -c
du -sh brandenburg_gate

cd "$ROOT/pretrained/nerfw_branden"
for f in scale8_epoch.19.ckpt scale2_epoch.29.ckpt; do
  [ -s "$f" ] || curl -sSL --retry 3 -o "$f" \
    "https://github.com/kwea123/nerf_pl/releases/download/nerfw_branden/$f"
done
ls -la
echo JOB_DONE
