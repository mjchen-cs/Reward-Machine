#!/usr/bin/env bash
# Applies our patch to the authors' NUDGE code (commit 0f6b221) and installs it in the current Python environment.
#   bash setup_nudge.sh        # GPU version (as used for the Loot runs)
#   bash setup_nudge.sh cpu    # CPU version (as used for all other NUDGE runs): replaces the hard-coded CUDA devices
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; N="$HERE/../third_party/NUDGE"
[ -d "$N" ] || bash "$HERE/../fetch_third_party.sh"
cd "$N"
git checkout -q 0f6b22100ebeb35b4876dd8069fccb30e199db67
git apply --check "$HERE/nudge_0f6b221.patch" 2>/dev/null && git apply "$HERE/nudge_0f6b221.patch" || echo "patch already applied?"
if [ "${1:-gpu}" = cpu ]; then
  grep -rlE "cuda" --include=*.py src nsfr | xargs sed -i "s/'cuda:0'/'cpu'/g; s/\"cuda:0\"/\"cpu\"/g; s/\"cuda\"/\"cpu\"/g; s/\.cuda()/.cpu()/g"
fi
(cd nsfr && pip install -q -e .)
echo "NUDGE ready in $N"
