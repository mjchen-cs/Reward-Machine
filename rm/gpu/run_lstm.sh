#!/bin/bash
# paper's recurrent baseline on the 6 evaluation maps, 500 updates (lower end of the paper's 500-1000). Finished runs are skipped.
cd "$(dirname "$0")"; PY=${PY:-python}; export IT;  export XLA_PYTHON_CLIENT_PREALLOCATE=false; mkdir -p logs
for t in mail abcd; do for m in 2 3 4 5 6 7; do [ -f logs/$t-$m.done ] || echo "$t $m"; done; done |
xargs -P "${JOBS:-6}" -L1 bash -c 'PY=$0; $PY office.py task=$1 map=$2 mode=lstm it=${IT:-500} > logs/$1-$2.log 2>&1 && touch logs/$1-$2.done' $PY
$PY - <<'P'
import json
for l in open('results-lstm.jsonl'):
    d=json.loads(l)
    if d['mode']=='lstm': print(d['task'],'map',d['map'],'success',round(d['final'],3))
P
