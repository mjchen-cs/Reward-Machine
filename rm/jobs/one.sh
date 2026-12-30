cd "$(dirname "$0")/.."; export JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
n=$(echo "z $*" | tr " =/" "___" | cut -c1-90); ${PY:-python} office.py "${@:2}" > log/$n.log 2>&1
