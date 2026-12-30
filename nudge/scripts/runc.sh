#!/bin/bash
# args: m env net lr eps seed
HERE="$(cd "$(dirname "$0")/.." && pwd)"; NUDGE=${NUDGE:-$HERE/../third_party/NUDGE}; OUT=${OUT:-$HERE/out}; mkdir -p "$OUT/logs" "$OUT/m"
cd "$NUDGE/src"
export OMP_NUM_THREADS=1
tag=ctrl_$1_$3_lr$4_e$5_s$6
[ -f $OUT/m/$tag.pt ] && exit 0
for try in 1 2 3; do
  python n4_ctrl.py train --m $1 --env $2 --net $3 --lr $4 --eps $5 --seed $6 --log $OUT/logs/$tag.txt --save $OUT/m/$tag.pt > $OUT/logs/$tag.out 2>&1
  rc=$?; echo "$tag try$try rc=$rc $(date +%H:%M)" >> $OUT/done1.txt
  [ -f $OUT/m/$tag.pt ] && break
done
