# When Is Reward-Machine Structure Necessary? — code and raw results

Code, raw run logs and analysis scripts for the paper *When Is Reward-Machine Structure Necessary? Strong Simple Controls
and Three Channels of Structural Value*. The raw logs behind the paper's result tables are in `results/`; the scripts in
`analysis/` and `nudge/analysis/` regenerate the appendix result tables, the NUDGE numbers and the figures from them without
re-running any experiment (see "Regenerating tables and figures").

## Layout

| Path | Contents |
|---|---|
| `rm/` | JAX code for the three reward-machine re-examinations and the channel experiments (single-file PPO in the style of PureJaxRL) |
| `rm/jobs/` | The shell runners and job lists we used, in the order of the log (`prereg/log_zh.md`) |
| `rm/gpu/` | GPU runs: noisy RMs (tuning on seed 0, evaluation on seeds 1-5) and the Prob-IRM LSTM premise check |
| `nudge/` | Fourth re-examination (NUDGE): patch to the authors' code, our control (`n4_ctrl.py` in the patch), run scripts and analysis |
| `analysis/` | `make_tables.py` and `make_figures.py`: all appendix tables and figures except the NUDGE ones |
| `results/rm/` | Raw results of the completed runs (one JSON object per run or per seed group, with config and final value; most also have a learning curve and wall time). Evaluation batches that were aborted are described in `prereg/log_zh.md` and have no entry here |
| `results/authors_code/` | Output of the run of the Prob-IRM authors' original code (Appendix F.4) |
| `results/nudge/` | NUDGE re-examination: per-episode returns of every run, zero-shot evaluations, final policies |
| `prereg/` | Pre-registration log (Appendix H), with a guide to how it maps to the paper |

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # JAX on CPU; use jax[cuda12] for rm/gpu/
bash fetch_third_party.sh                # authors' repositories at the commits we used (MIT); see THIRD_PARTY.md
```

The environment tables `rm/tab.npz` (Traffic Light, Kitchen) and `rm/off.npz` (OfficeWorld) are included; they were exported
from the authors' environments with `rm/tables.py` and `rm/offtab.py`, and `rm/cmp.py` checks our JAX Traffic Light and
Kitchen against the original code (23,271 steps; output in `results/rm/cmp.json`). The GeoGrid offline data are read from
`third_party/ground-compose-reinforce`.

## Where each result comes from

Run the scripts in `rm/` from inside `rm/` (they read and append to files in the working directory). Arguments are
`key=value` pairs; the exact lines we ran are in `rm/jobs/`.

| Paper | Script | Raw results |
|---|---|---|
| Noisy RMs: Table 1, Tables 8-9, Figure 10 | `rm/gpu/run.py` (tuning on seed 0, then seeds 1-5) | `results/rm/results-rm.jsonl` |
| Prob-IRM: Table 1, Tables 10-11, Figures 2 and 17 | `rm/office.py` (maps 0-1 tuning, maps 2-7 evaluation) | `results/rm/off.jsonl`, `off_tune*.jsonl` |
| Prob-IRM premise (Table 17) | `rm/gpu/run_lstm.sh` | `results/rm/results-lstm.jsonl` |
| Prob-IRM noise (Table 16, Figure 18), ordered-visit tasks and shaping ablation (Section 6.2, Table 15, Figures 5 and 14) | `rm/office_n.py` | `results/rm/noise.jsonl`, `noise_tuning.jsonl` |
| GCR: Table 1, Table 12; coverage sweep and J_E (Section 6.1, Tables 18-19, Figures 4, 15, 16) | `rm/geo2.py` (label predictor and reward model), `rm/geo3.py` (PPO); runners `p1.sh`, `p1b.sh`, `je.sh`, `seed.sh` | `results/rm/geo.jsonl` |
| Simplified Traffic (Sections 6.3-6.4, Tables 3 and 14, Figures 6, 12, 13) | `rm/ppo.py env=TS7/TS11/TS15/TS21`; runners `ts.sh`, `tb.sh` | `results/rm/res.jsonl` |
| NUDGE (Table 1, Table 13, Figure 11) | `nudge/` (see below) | `results/nudge/` |

In the noisy-RM re-examination the control also receives the previous action, the previous reward and an episode-start flag
(`rin=1` in the configs); the paper's baseline does not (`rin=0`). The simplified Traffic runs all use `rin=0`.

`rm/ppo.py` and `rm/gpu/ppo.py` share the PPO implementation; the former also contains the simplified Traffic task, RM
shaping and the event bit. Models for the GCR control (`rm/rm_lab*.pkl`) are the trained label predictors and reward models
behind the reported runs; `geo2.py` retrains them.

## NUDGE

```bash
bash nudge/setup_nudge.sh cpu            # or without "cpu" for the GPU version
cd nudge
cat scripts/queue1.txt | xargs -P 4 -L 1 bash   # neural PPO (seeds 1-5) and the control's tuning grid (seed 0)
python analysis/mkq2.py                         # freeze the best control configuration per game; writes scripts/queue2.txt
cat scripts/queue2.txt | xargs -P 4 -L 1 bash   # frozen control, seeds 1-5
cat scripts/queueL.txt | xargs -P 4 -L 1 bash   # NUDGE on GetOut and 3Fishes, seeds 1-5 (CPU)
bash run_gpu.sh main                            # NUDGE on Loot (5 seeds in parallel on one GPU) and Loot-C zero-shot
cat scripts/queueE.txt | xargs -P 4 -L 1 bash   # zero-shot evaluations on GetOut+ and Loot-C
cat scripts/queue3.txt | xargs -P 4 -L 1 bash   # ablations (runa.sh); the runc.sh lines repeat queue2 and are skipped if done
```

Training return is the mean return of episodes that end in the last 80k of 800k steps (`nudge/analysis/analyze.py`);
zero-shot return is the mean over 50 episodes at seed 1000. Ablations use `scripts/runa.sh` with `--inp neural` or
`--havekey 1`. Two 3Fishes NUDGE runs were interrupted by restarts of our machine and rerun from scratch; their partial logs
are in `results/nudge/cpu/logs_interrupted/` and are not used.

## Regenerating tables and figures

```bash
cd analysis && python make_tables.py && python make_figures.py ../results/rm figs   # appendix tables and figures
cd ../nudge/analysis && python mktex.py && python fig.py                            # NUDGE rows of Table 1, Table 13, Figure 11
```

## Compute

Most runs used a 4-core CPU; the noisy-RM runs, the Prob-IRM LSTM premise check and NUDGE on Loot used one RTX 5090.
Wall times are recorded for most runs in `results/rm/*.jsonl` (`sec`) and summarised in Appendix L of the paper.

## License

MIT (see `LICENSE`). Third-party code is not included; see `THIRD_PARTY.md`.
