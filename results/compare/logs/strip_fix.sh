#!/usr/bin/env bash
# TEMPORARY strip study (1 Dec 2026): can the two fixes stop MH-MCTS leaving unseen strips?
# 100 x 50 m, 1 UAV, IGd_BM_R5, 100 steps, stride 1, 10 runs (seeds 42+i; seed 42 = the replayed case).
#   A: HLP keeps a region open while > 1 % of it is unseen; its work >= its unseen bits (MHConfig.unseen)
#   B: LLP discounts later looks of its 4-move plan (reward_discount 0.9)
#   A+B. The original MH-MCTS on these seeds: report_n1_seed42_strides.
cd /home/bota/repos/mh-dec-mcts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
M="mhmcts:horizon=4,rollout=greedy"
python scripts/run.py configs/swarm_rect.yaml --setting IGd_BM_R5 --n 1 --runs 10 \
  --planners $M,unseen=0.01 $M,reward_discount=0.9 $M,unseen=0.01,reward_discount=0.9 \
  --jobs 20 --out results/compare --tag strip_fix_n1 > results/compare/logs/strip_fix_n1.txt 2>&1 \
  && echo "$(date '+%F %T') done" || echo "$(date '+%F %T') FAILED"
