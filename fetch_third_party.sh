#!/usr/bin/env bash
# Downloads the authors' public repositories at the commits we used into ./third_party.
# All five are MIT-licensed. Only the data-export scripts (rm/tables.py, rm/offtab.py, rm/cmp.py),
# the GeoGrid offline data (rm/geo1.py) and the NUDGE re-examination need them.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p third_party; cd third_party
get() { # name url commit
  [ -d "$1" ] || git clone -q "$2" "$1"
  git -C "$1" checkout -q "$3"; echo "$1 @ $3"
}
get reward-machines-noisy-environments https://github.com/andrewli77/reward-machines-noisy-environments af9883a1d382b8f2fe3a650faaa4fdda29d69ae1
get Prob-IRM               https://github.com/rparac/Prob-IRM               96e4165ed1abf2f23b058d257bd4d39727e32f6f
get gym-subgoal-automata   https://github.com/rparac/gym-subgoal-automata   3f6538189cd16ae8e8741453979fc733e0b53eda
get ground-compose-reinforce https://github.com/andrewli77/ground-compose-reinforce 8f7951a529fb51bf370dbf7ae3814bf569f5c446
get NUDGE                  https://github.com/k4ntz/NUDGE                  0f6b22100ebeb35b4876dd8069fccb30e199db67
