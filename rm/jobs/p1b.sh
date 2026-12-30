#!/bin/bash
cd "$(dirname "$0")/.."; export JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
t=k${1/./p}; grep -qx "$1 $2" done_p1b.txt 2>/dev/null && exit
${PY:-python} geo3.py task=0 rew=learned pkl=rm_lab${t}_$2 frames=2.5e6 lr=1e-3 nm=16 bon=0. ent=0.01 T=32 seed=$2 > p1b_${t}_$2.log 2>&1 && echo "$1 $2" >> done_p1b.txt
