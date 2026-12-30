#!/bin/bash
cd "$(dirname "$0")/.."; export JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
n=$(echo "$*" | tr " =" "__" | cut -c1-150); grep -qx "$n" done_seed.txt 2>/dev/null && exit 0
if [ "$1" = geo ]; then s=$2; shift 2
  [ -f rm_labw20_$s.pkl ] || ${PY:-python} geo2.py lab 5000 $s 20 w20 > nlog/sd_pred_$s.log 2>&1
  ${PY:-python} geo3.py task=2 rew=learned pkl=rm_labw20_$s frames=15e6 lr=1e-3 nm=16 bon=0.3 ent=0.01 T=32 seed=$s "$@" > nlog/sd_$n.log 2>&1 || exit 1
else ${PY:-python} ppo.py "$@" L=32 ent=0.03 advn=1 frames=25e6 tag=ts > nlog/sd_$n.log 2>&1 || exit 1; fi
echo "$n" >> done_seed.txt
