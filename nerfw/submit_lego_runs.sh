#!/bin/bash
# Submit the lego training runs of this project, each as a chain of two jobs because one
# run does not fit in the 8-hour GPU limit (the second job resumes where the first stopped
# and exits at once if the run is already evaluated).
#
#   nerf_orig   plain NeRF on the clean lego images          (repo README: 30.93 dB)
#   nerfw_all   NeRF-W on color-perturbed + occluded images  (repo README: 24.86 dB)
#   nerf_all    plain NeRF on the same perturbed images, the control that shows what
#               NeRF-W's additions buy                       (repo README: 18.83 dB)
#   nerfa_all   NeRF-A (appearance embedding only) on the same perturbed images
#   nerfu_all   NeRF-U (transient head only) on the same perturbed images
#               -> the ablation: which of the two additions protects images and geometry
#
# Extra seeds: the repository sets no random seed, so submitting a run again under another
# name gives an independent repetition, e.g.  SEEDS="2 3" bash code/nerfw/submit_lego_runs.sh
# submits nerf_orig_s2, nerf_orig_s3, ... instead of the first runs.
#
# Usage: cd <project root> && bash code/nerfw/submit_lego_runs.sh
#
# The other cells of the NeRF-W paper's Table 3 use the same script; for example
#   NeRF-A on color:      EXP=nerfa_color PERTURB="color" FLAGS="--encode_a"
#   NeRF-U on occluders:  EXP=nerfu_occ   PERTURB="occ"   FLAGS="--encode_t --beta_min 0.1"
set -eo pipefail
source "${NERFW_ROOT:-$PWD}/code/config.sh"
cd "$ROOT"

chain () {  # name, perturb, flags
  local exp="EXP=$1,PERTURB=$2,FLAGS=$3"
  local j1 j2
  j1=$(sbatch --parsable --job-name="$1" --export=ALL,"$exp" code/nerfw/train_eval.sbatch)
  j2=$(sbatch --parsable --job-name="$1" --export=ALL,"$exp" --dependency=afterany:"$j1" code/nerfw/train_eval.sbatch)
  echo "$1: jobs $j1 -> $j2"
}
for s in ${SEEDS:-first}; do
  sfx=""; if [ "$s" != first ]; then sfx=_s$s; fi
  chain "nerf_orig$sfx" ""          ""
  chain "nerfw_all$sfx" "color occ" "--encode_a --encode_t --beta_min 0.1"
  chain "nerf_all$sfx"  "color occ" ""
  chain "nerfa_all$sfx" "color occ" "--encode_a"
  chain "nerfu_all$sfx" "color occ" "--encode_t --beta_min 0.1"
done
