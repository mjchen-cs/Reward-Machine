export JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" OMP_NUM_THREADS=1
xargs -P 4 -I{} sh -c 'taskset -c $(( $(echo "{}" | cksum | cut -d" " -f1) % 4 )) true; ${PY:-python} ppo.py {} >> log/$(echo "{}" | tr " =" "__").log 2>&1'
