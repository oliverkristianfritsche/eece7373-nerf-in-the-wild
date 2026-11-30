#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=n2m_brandenburg_export
#SBATCH --output=logs/%x.%j.out
#
# Copy the nerf2mesh meshes of the Brandenburg scene (n2m_train.sbatch) into the nerf_pl frame
# and render them from the cameras of brandenburg_out/cameras.json, like the NeRF-W mesh.
# For each stage N that has a mesh (stage 0: .ply, stage 1: .obj), in brandenburg_out/:
#   nerf2mesh_stageN_nerfplframe.ply       cascade 0: the unit cube of nerf2mesh, which holds the gate
#   nerf2mesh_stageN_all_nerfplframe.ply   all cascades (with the surroundings); not rendered,
#                                          because the cameras stand inside its outer shells
#   renders/nerf2mesh_stageN_<camera>.png  renders of the cascade-0 mesh
#
#   cd <project root> && sbatch code/brandenburg/n2m_export_render.sbatch
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
export PYTHONNOUSERSITE=1
cd "$ROOT"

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
OUT=$ROOT/brandenburg_out
mkdir -p "$OUT/renders"
export_mesh() { "$PY_N2M" "$CODE/brandenburg/n2m_export_mesh.py" --frame "$DATA/n2m_frame.json" "$@"; }

for STAGE in 0 1; do
  EXT=ply; if [ "$STAGE" = 1 ]; then EXT=obj; fi
  if [ ! -f "$WS/mesh_stage$STAGE/mesh_0.$EXT" ]; then echo "no stage $STAGE mesh"; continue; fi
  echo "=== stage $STAGE"
  P=$OUT/${NAME}_stage$STAGE
  export_mesh --mesh "$WS/mesh_stage$STAGE/mesh_0.$EXT" --out "${P}_nerfplframe.ply"
  export_mesh --mesh "$WS"/mesh_stage$STAGE/mesh_[0-9].$EXT --out "${P}_all_nerfplframe.ply"
  "$PY_MESH" "$CODE/mesh_eval/render_mesh.py" --mesh "${P}_nerfplframe.ply" \
    --cameras "$OUT/cameras.json" --out_dir "$OUT/renders" --prefix "${NAME}_stage${STAGE}_"
done
echo "JOB_DONE"
