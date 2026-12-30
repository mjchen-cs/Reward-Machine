cd "$(dirname "$0")/.."
cat jobs_ts15.txt | xargs -P 4 -L1 ./ts.sh
cat jobs10.txt | xargs -P 4 -L1 ./none10.sh
echo ALLDONE > run10.done
