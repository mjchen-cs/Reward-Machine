#!/bin/bash
# zero-shot eval of NUDGE on GetOut+. arg: seed
HERE="$(cd "$(dirname "$0")/.." && pwd)"; NUDGE=${NUDGE:-$HERE/../third_party/NUDGE}; OUT=${OUT:-$HERE/out}; mkdir -p "$OUT/logs" "$OUT/m"
cd "$NUDGE/src"; export OMP_NUM_THREADS=1
tag=logic_getoutplus_s$1
grep -q "\"tag\": \"$tag\"" $OUT/zeroshot.jsonl 2>/dev/null && exit 0
python n4_eval.py --alg logic --m getout --env getoutplus --rules getoutplus --model $OUT/m/logic_getout_s$1.pt --episodes 50 --seed 1000 --out $OUT/zeroshot.jsonl --tag $tag > $OUT/logs/ev_$tag.out 2>&1
