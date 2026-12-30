cd "$(dirname "$0")/.."; export JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
n=$(echo "$*" | tr " =/" "___" | cut -c1-120)
grep -q "\"$n\"" done10.txt 2>/dev/null && exit 0
${PY:-python} office_n.py "$@" > nlog/$n.log 2>&1 && echo "\"$n\"" >> done10.txt
