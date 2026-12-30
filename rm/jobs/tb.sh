#!/bin/bash
cd "$(dirname "$0")/.."; export JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
n=$(echo "$*" | tr " =" "__"); grep -qx "$n" done_tb.txt 2>/dev/null && exit 0
${PY:-python} ppo.py "$@" L=32 ent=0.03 advn=1 frames=25e6 tag=tb > nlog/tb_$n.log 2>&1 && echo "$n" >> done_tb.txt
