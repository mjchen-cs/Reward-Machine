#!/bin/bash
# args: alg mode env rules seed
HERE="$(cd "$(dirname "$0")/.." && pwd)"; NUDGE=${NUDGE:-$HERE/../third_party/NUDGE}; OUT=${OUT:-$HERE/out}; mkdir -p "$OUT/logs" "$OUT/m"
cd "$NUDGE/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 N4_STEPS=800000
tag=$1_$3_s$5
[ -f $OUT/m/$tag.pt ] && exit 0
R=""; [ "$4" != none ] && R="-r $4"
for try in 1 2 3; do
  rm -f $OUT/logs/$tag.txt
  N4_LOG=$OUT/logs/$tag.txt N4_SAVE=$OUT/m/$tag.pt python train.py -s $5 -alg $1 -m $2 -env $3 $R > $OUT/logs/$tag.out 2>&1
  rc=$?; echo "$tag try$try rc=$rc $(date +%H:%M)" >> $OUT/done1.txt
  [ -f $OUT/m/$tag.pt ] && break
done
