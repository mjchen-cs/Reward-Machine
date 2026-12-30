#!/usr/bin/env bash
# NUDGE on Loot, seeds 1-5 in parallel on one GPU, followed by zero-shot evaluation on Loot-C (50 episodes, seed 1000).
# Run `bash setup_nudge.sh` first. procgen is compiled on first use and needs Qt5 and cmake
# (Ubuntu: sudo apt-get install -y qtbase5-dev cmake build-essential).
#   bash run_gpu.sh test   # 3000 steps, speed check
#   bash run_gpu.sh main   # full runs; finished seeds are skipped when restarted
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; MODE=${1:-test}; JOBS=${JOBS:-5}
OUT=${OUT:-$HERE/out_gpu}; mkdir -p "$OUT/logs" "$OUT/models"
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "torch does not see a GPU"; exit 1; }
cd "$HERE/../third_party/NUDGE/src"; export OMP_NUM_THREADS=2 OUT
run() { # env seed steps
  tag=logic_$1_s$2; [ -f "$OUT/models/$tag.pt" ] && return 0
  rm -f "$OUT/logs/$tag.txt"
  N4_STEPS=$3 N4_LOG="$OUT/logs/$tag.txt" N4_SAVE="$OUT/models/$tag.pt" \
    python train.py -s $2 -alg logic -m $1 -env $1 -r ${1}_bs_rf1 > "$OUT/logs/$tag.out" 2>&1 || true
  if [ -f "$OUT/models/$tag.pt" ]; then echo "$tag finished"; else echo "$tag FAILED, see $OUT/logs/$tag.out"; tail -n 5 "$OUT/logs/$tag.out"; fi
}
export -f run
if [ "$MODE" = test ]; then
  s=$(date +%s); N4_STEPS=3000 N4_LOG="$OUT/test.txt" python train.py -s 0 -alg logic -m loot -env loot -r loot_bs_rf1 > "$OUT/test.out" 2>&1 || true
  [ -s "$OUT/test.txt" ] || { echo "speed test failed:"; tail -n 8 "$OUT/test.out"; exit 1; }
  echo "loot: 3000 steps in $(( $(date +%s)-s )) s"; exit 0
fi
for s in 1 2 3 4 5; do echo "loot $s 800000"; done | xargs -P $JOBS -L 1 bash -c 'run "$0" "$1" "$2"'
for s in 1 2 3 4 5; do
  python n4_eval.py --alg logic --m loot --env lootcolor --rules loot_bs_rf1 --model "$OUT/models/logic_loot_s$s.pt" \
    --episodes 50 --seed 1000 --out "$OUT/zeroshot.jsonl" --tag logic_lootcolor_s$s
done
echo "all done"
