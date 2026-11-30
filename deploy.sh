#!/bin/bash
# Copy this repository, including the two submodules in external/, to <project root>/code on
# the cluster, which is where the job scripts expect to find it. Results, slides and git
# metadata are not copied.
#
# Usage:   bash deploy.sh [ssh-host] [project-root-on-cluster]
# Default: bash deploy.sh explorer '/scratch/$USER/eece7373_nerfw'
set -eo pipefail
HOST=${1:-explorer}
REMOTE_ROOT=${2:-'/scratch/$USER/eece7373_nerfw'}
cd "$(dirname "$0")"

# The submodules must be checked out at the commits pinned in config.sh.
pin () { grep -E "^$1=" config.sh | sed -E 's/^[A-Z0-9_]+=([0-9a-f]+).*/\1/'; }
check () {  # path, expected commit
  local have
  have=$(git -C "$1" rev-parse HEAD 2>/dev/null || true)
  if [ "$have" != "$2" ]; then
    echo "deploy.sh: $1 is at '${have:-missing}', config.sh pins $2." >&2
    echo "           Run: git submodule update --init" >&2
    exit 1
  fi
}
check external/nerf_pl   "$(pin NERF_PL_COMMIT)"
check external/nerf2mesh "$(pin NERF2MESH_COMMIT)"

# Record exactly what is being deployed; every job prints this file into its log.
{
  echo "deployed $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "repository $(git rev-parse --verify -q HEAD || echo 'no-commit-yet')$(git status --porcelain 2>/dev/null | grep -q . && echo ' +uncommitted-changes')"
  echo "external/nerf_pl $(git -C external/nerf_pl rev-parse HEAD)"
  echo "external/nerf2mesh $(git -C external/nerf2mesh rev-parse HEAD)"
} > DEPLOYED_VERSIONS

tar -cf - --exclude=.git --exclude=./results --exclude=./slides --exclude=./.claude \
    --exclude='*.pyc' --exclude=__pycache__ . \
  | ssh -o BatchMode=yes "$HOST" "
      set -e
      R=$REMOTE_ROOT
      mkdir -p \$R/code \$R/logs
      # Files are overwritten in place, never deleted first: jobs that are starting read
      # code/ at run time. A file removed from the repository therefore lingers on the
      # cluster until it is deleted there by hand.
      tar -xf - -C \$R/code
      # Normalise line endings. A Windows checkout can give CRLF, also inside the submodules,
      # which breaks shell scripts on the cluster. Upstream files are LF, so this restores them.
      find \$R/code -type f \( -name '*.sh' -o -name '*.sbatch' -o -name '*.py' -o -name '*.txt' -o -name '*.md' -o -name '*.patch' -o -name '*.cpp' -o -name '*.cu' -o -name '*.h' -o -name '*.json' \) -exec sed -i 's/\r\$//' {} +
      echo deployed to \$R/code:
      cat \$R/code/DEPLOYED_VERSIONS
      cd \$R/code && find . -path ./external -prune -o -type f -print | sort
    "
rm -f DEPLOYED_VERSIONS
