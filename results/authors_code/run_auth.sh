#!/bin/bash
# The authors' original Prob-IRM code (third_party/Prob-IRM), Perfect RM, one map per run (env seed = run.seed), 200 iterations.
# Run from third_party/Prob-IRM inside an environment with its requirements (Ray 2.40). The public repository lacks the
# visual_minecraft module, which is unrelated to OfficeWorld; we added an empty stub for it.
# x is the per-step detector accuracy that gives a posterior of 0.8 (Appendix F.3).
cd "$(dirname "$0")/../../third_party/Prob-IRM"; export PYTHONPATH=$PWD
P=${PY:-python}; C="rm_learner.ex_penalty_multiplier=8 run.use_perfect_rm=True run.num_agents=1 run.num_env_runners=1 run.stop_iters=200 +hyperparams/with_rm=configabcd"
$P ray_tests/hydra_RM_learning_PPO.py env/office-world@env=visit_abcd run.name=auth_abcd_m5_q08 run.seed=5 rm_learner.min_penalty=8 $C +experiment=vanilla_a_symmetric_error x=0.997668981552124 > auth_abcd.log 2>&1 &
sleep 90
$P ray_tests/hydra_RM_learning_PPO.py env/office-world@env=deliver_coffee_mail run.name=auth_mail_m0_q08 run.seed=0 rm_learner.min_penalty=4 $C +experiment=vanilla_coffee_symmetric_error x=0.995305061340332 > auth_mail.log 2>&1 &
wait
