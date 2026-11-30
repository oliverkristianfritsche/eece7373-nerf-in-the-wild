#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --job-name=setup_mesh_eval
#SBATCH --output=logs/%x.%j.out
#
# One-time setup of the mesh-evaluation environment (Open3D ray casting, trimesh, scipy).
# Kept separate from the NeRF-W environment so that pinned stack is not disturbed.
# The Open3D install takes a long time on a network file system (about 30 minutes here).
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
cd "$ROOT"

if [ ! -x "$PY_MESH" ]; then
  "$UV" venv --python 3.10 --seed "$ROOT/env_mesh"
fi
"$PY_MESH" -m pip install -q numpy==1.26.4 scipy==1.15.3 trimesh==5.2.2 open3d==0.19.0 matplotlib scikit-image==0.25.2
"$PY_MESH" -c "import open3d, numpy, scipy, trimesh; print('open3d', open3d.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'trimesh', trimesh.__version__)"
echo SETUP_DONE
