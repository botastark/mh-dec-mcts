#!/usr/bin/env bash
# TEMPORARY strip study (1 Dec 2026): deadline-aware region pull WITHOUT the coverage guard.
# Same settings as strip_fix.sh: 100 x 50 m, 1 UAV, IGd_BM_R5, 100 steps, stride 1, 10 runs (seeds 42+i).
#   D:      g2 = work left undone at step 100 (MHConfig.deadline)
#   A+D:    + region open while > 1 % unseen (unseen bonus in work)
#   A2+D:   + region open while > 1 % unseen, work = full entropy
cd /home/bota/repos/mh-dec-mcts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
M="mhmcts:horizon=4,rollout=greedy"
python scripts/run.py configs/swarm_rect.yaml --setting IGd_BM_R5 --n 1 --runs 10 \
  --planners $M,deadline=true $M,unseen=0.01,deadline=true $M,unseen=0.01,work=entropy,deadline=true \
  --jobs 30 --out results/compare --tag strip_deadline_n1 > results/compare/logs/strip_deadline_n1.txt 2>&1 \
  && echo "$(date '+%F %T') done" || echo "$(date '+%F %T') FAILED"
