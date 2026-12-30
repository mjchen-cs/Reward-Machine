#!/bin/bash
# zero-shot eval of baseline ppo. args: m env seed
HERE="$(cd "$(dirname "$0")/.." && pwd)"; NUDGE=${NUDGE:-$HERE/../third_party/NUDGE}; OUT=${OUT:-$HERE/out}; mkdir -p "$OUT/logs" "$OUT/m"
cd "$NUDGE/src"; export OMP_NUM_THREADS=1
tr=$1; tag=ppo_$2_s$3
grep -q "\"tag\": \"$tag\"" $OUT/zeroshot.jsonl 2>/dev/null && exit 0
for try in 1 2 3; do
  python n4_eval.py --alg ppo --m $1 --env $2 --model $OUT/m/ppo_$1_s$3.pt --episodes 50 --seed 1000 --out $OUT/zeroshot.jsonl --tag $tag > $OUT/logs/ev_$tag.out 2>&1
  grep -q "\"tag\": \"$tag\"" $OUT/zeroshot.jsonl && break
done
