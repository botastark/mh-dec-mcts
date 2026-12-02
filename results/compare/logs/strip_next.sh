#!/usr/bin/env bash
# TEMPORARY strip study (1 Dec 2026): next fixes. Same settings as strip_fix.sh: 100 x 50 m, 1 UAV, IGd_BM_R5,
# 100 steps, stride 1, 10 runs (seeds 42+i). All with A (region open while > 1 % unseen).
#   A + hard guard (tour committed at take-over, 2-opt), A + deadline + soft guard (g2 weight rises as slack
#   shrinks), A + guided rollouts (4 more rollout steps towards the HLP's target region)
cd /home/bota/repos/mh-dec-mcts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
M="mhmcts:horizon=4,rollout=greedy,unseen=0.01"
python scripts/run.py configs/swarm_rect.yaml --setting IGd_BM_R5 --n 1 --runs 10 \
  --planners $M,guard=5 $M,deadline=true,guard=5,guard_mode=soft $M,guided=4 \
  --jobs 30 --out results/compare --tag strip_next_n1 > results/compare/logs/strip_next_n1.txt 2>&1 \
  && echo "$(date '+%F %T') done" || echo "$(date '+%F %T') FAILED"
