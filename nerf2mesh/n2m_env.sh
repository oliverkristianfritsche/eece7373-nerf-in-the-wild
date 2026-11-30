#!/bin/bash
# Build/run settings shared by the nerf2mesh job scripts. Source it after config.sh.
#
# Cluster-specific: `module load cuda/12.1.1` provides nvcc, which the CUDA extensions of
# nerf2mesh and nvdiffrast are compiled with (the toolkit matches torch 2.1.0+cu121).

# Environment modules are not initialised in a non-interactive job shell.
set +e
source /etc/profile
module load cuda/12.1.1
set -e
if ! command -v nvcc >/dev/null; then echo "n2m_env.sh: nvcc not found (cuda module)" >&2; exit 1; fi

N2M_ENV=$ROOT/env_n2m
export PYTHONNOUSERSITE=1          # ignore packages in ~/.local
export PATH=$N2M_ENV/bin:$PATH     # torch's extension builder calls the `ninja` installed there

# nvdiffrast compiles its two plugins at first use, with torch's extension builder, for the GPU
# model of the node it runs on (it cannot be built on a node without GPU). Compiled plugins are
# therefore kept per GPU model; the first GPU job on each model spends a few minutes compiling.
N2M_GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr -c 'A-Za-z0-9\n' '_' || true)
export TORCH_EXTENSIONS_DIR=$N2M_ENV/torch_extensions/${N2M_GPU:-nogpu}

# nvdiffrast's OpenGL rasterizer plugin is compiled against EGL/OpenGL. The compute nodes have
# the run-time libraries (libEGL.so.1, libGL.so.1, NVIDIA's EGL driver) but neither the headers
# nor the unversioned .so names the linker looks for. setup_nerf2mesh.sbatch puts the libglvnd
# headers and two symbolic links under env_n2m; these variables make gcc find them.
N2M_GLVND=$N2M_ENV/libglvnd        # headers: EGL/, GL/, KHR/
N2M_GL_LINK=$N2M_ENV/gl_link       # libGL.so, libEGL.so -> /usr/lib64/lib*.so.1
export CPATH=$N2M_GLVND/include${CPATH:+:$CPATH}
export LIBRARY_PATH=$N2M_GL_LINK${LIBRARY_PATH:+:$LIBRARY_PATH}
