# Third-party code and data

This repository does not vendor any third-party repository. `fetch_third_party.sh` downloads them at the commits we used.
All five are released under the MIT License by their authors.

| Repository | Commit | Used for |
|---|---|---|
| andrewli77/reward-machines-noisy-environments | af9883a | Traffic Light and Kitchen: `rm/tables.py` exports the observation tables `rm/tab.npz`; `rm/cmp.py` checks our JAX environments against the original step by step |
| rparac/gym-subgoal-automata | 3f65381 | OfficeWorld maps and events: `rm/offtab.py` exports `rm/off.npz` |
| rparac/Prob-IRM | 96e4165 | Run of the authors' original code (`results/authors_code/`) |
| andrewli77/ground-compose-reinforce | 8f7951a | GeoGrid offline dataset read by `rm/geo1.py` |
| k4ntz/NUDGE | 0f6b221 | Fourth re-examination; our changes are in `nudge/nudge_0f6b221.patch` |

`rm/tab.npz` and `rm/off.npz` are derived from the first two repositories (environment tables exported by the scripts above) and are included so that the experiments run without installing them. The NUDGE patch modifies files of k4ntz/NUDGE (MIT) and adds three new files (`src/n4_ctrl.py`, `src/n4_eval.py`, `src/environments/getout/n4_wrapper.py`).
