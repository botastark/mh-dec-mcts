#!/usr/bin/env bash
# TEMPORARY strip study (1 Dec 2026): coverage guard, alone and with A2 + deadline-aware pull.
# Same settings as strip_fix.sh: 100 x 50 m, 1 UAV, IGd_BM_R5, 100 steps, stride 1, 10 runs (seeds 42+i).
#   G:        mhmcts + CoverageGuard (margin 5 steps, cover at level 3)
#   G+A2+D:   + region open while > 1 % unseen, work = full entropy, g2 = work left undone at step 100
cd /home/bota/repos/mh-dec-mcts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
M="mhmcts:horizon=4,rollout=greedy"
python scripts/run.py configs/swarm_rect.yaml --setting IGd_BM_R5 --n 1 --runs 10 \
  --planners $M,guard=5 $M,guard=5,unseen=0.01,work=entropy,deadline=true \
  --jobs 20 --out results/compare --tag strip_guard_n1 > results/compare/logs/strip_guard_n1.txt 2>&1 \
  && echo "$(date '+%F %T') done" || echo "$(date '+%F %T') FAILED"
