#!/bin/bash
cd "$(dirname "$0")/.."; export JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
n=$(echo "$*" | tr " =" "__" | cut -c1-150); grep -qx "$n" done_je.txt 2>/dev/null && exit 0
${PY:-python} geo3.py "$@" > nlog/je_$n.log 2>&1 && echo "$n" >> done_je.txt
