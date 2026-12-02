#!/usr/bin/env bash
# TEMPORARY strip study (1 Dec 2026): lam set to one look at level 3 (rate=5930 bits/step) instead of level 0
# (1512). Same settings as strip_fix.sh: 100 x 50 m, 1 UAV, IGd_BM_R5, 100 steps, stride 1, 10 runs (seeds 42+i).
#   A + rate, A + deadline + rate
cd /home/bota/repos/mh-dec-mcts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
M="mhmcts:horizon=4,rollout=greedy"
python scripts/run.py configs/swarm_rect.yaml --setting IGd_BM_R5 --n 1 --runs 10 \
  --planners $M,unseen=0.01,rate=5930 $M,unseen=0.01,deadline=true,rate=5930 \
  --jobs 20 --out results/compare --tag strip_rate_n1 > results/compare/logs/strip_rate_n1.txt 2>&1 \
  && echo "$(date '+%F %T') done" || echo "$(date '+%F %T') FAILED"
