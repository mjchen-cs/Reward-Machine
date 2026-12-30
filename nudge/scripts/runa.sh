#!/bin/bash
# ablation. args: m net lr eps seed name opts...
HERE="$(cd "$(dirname "$0")/.." && pwd)"; NUDGE=${NUDGE:-$HERE/../third_party/NUDGE}; OUT=${OUT:-$HERE/out}; mkdir -p "$OUT/logs" "$OUT/m"
cd "$NUDGE/src"; export OMP_NUM_THREADS=1
m=$1; net=$2; lr=$3; ep=$4; s=$5; name=$6; shift 6
tag=abl_${name}_$m_s$s; tag=abl_${name}_${m}_s$s
[ -f $OUT/m/$tag.pt ] && exit 0
for try in 1 2 3; do
  python n4_ctrl.py train --m $m --env $m --net $net --lr $lr --eps $ep --seed $s "$@" --log $OUT/logs/$tag.txt --save $OUT/m/$tag.pt > $OUT/logs/$tag.out 2>&1
  echo "$tag try$try rc=$? $(date +%H:%M)" >> $OUT/done1.txt
  [ -f $OUT/m/$tag.pt ] && break
done
