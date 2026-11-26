#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --job-name=gt_lego
#SBATCH --output=logs/%x.%j.out
#
# Ground-truth lego geometry, the way the nerf2mesh authors obtained theirs: export the
# original Blender scene to a mesh (ashawkey/nerf2mesh issues #12, #43, #46).
#
#   1) Original NeRF-synthetic .blend files. The NeRF authors' link (bmild/nerf issue #59)
#      is dead, so this downloads the community re-upload from bmild/nerf issue #198 and
#      checks its SHA-256. It is third-party data: it is unpacked into its own directory and
#      only ever opened with --disable-autoexec, so no script stored in a .blend is executed.
#   2) Blender (pinned LTS release) from download.blender.org.
#   3) gt/export_gt_mesh.py writes gt/lego_gt.ply in dataset world coordinates.
set -eo pipefail
source "${NERFW_ROOT:-$SLURM_SUBMIT_DIR}/code/config.sh"
mkdir -p "$ROOT/gt/blend_reupload" "$ROOT/tools"

cd "$ROOT/gt/blend_reupload"
if [ ! -s blend_files_fixed.zip ]; then
  curl -sSL --retry 3 -A "Mozilla/5.0" -o blend_files_fixed.zip \
    "https://drive.usercontent.google.com/download?id=$BLEND_ZIP_DRIVE_ID&export=download&confirm=t"
fi
echo "$BLEND_ZIP_SHA256  blend_files_fixed.zip" | sha256sum -c -
unzip -q -n blend_files_fixed.zip
LEGO_BLEND=$ROOT/gt/blend_reupload/blend_files_fixed/lego.blend
ls -la "$LEGO_BLEND"

cd "$ROOT/tools"
if [ ! -x "$BLENDER" ]; then
  TAR=blender-$BLENDER_VERSION-linux-x64.tar.xz
  curl -sSL --retry 3 -o "$TAR" "https://download.blender.org/release/Blender${BLENDER_VERSION%.*}/$TAR"
  tar -xf "$TAR" && rm -f "$TAR"
fi

"$BLENDER" --background --factory-startup --disable-autoexec "$LEGO_BLEND" \
  --python "$CODE/gt/export_gt_mesh.py" -- "$ROOT/gt/lego_gt.ply" 2>&1 \
  | grep -v -E "^$|Dependency cycle|depends on|via '|Detected [0-9]+ dependency"
ls -la "$ROOT/gt/lego_gt.ply"
echo JOB_DONE
