#!/usr/bin/env bash
# 400 x 160 m field at stride 4 (MH-MCTS took ~300 s/step at stride 1). 4 UAVs, range 5, 10 runs, seeds 42+i;
# greedy on the same runs: wide_n4_R5_seed42.
cd /home/bota/repos/mh-dec-mcts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run.py configs/swarm_wide.yaml --setting IGd_BM_R5 --n 4 --runs 10 \
  --planners decmcts:horizon=4,rollout=greedy,stride=4 mhmcts:horizon=4,rollout=greedy,stride=4 \
  --jobs 10 --out results/compare --tag wide_n4_R5_seed42_stride4 > results/compare/logs/wide_n4_R5_seed42_stride4.txt 2>&1 \
  && echo "$(date '+%F %T') done" || echo "$(date '+%F %T') FAILED"
