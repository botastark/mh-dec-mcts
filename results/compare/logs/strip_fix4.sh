#!/usr/bin/env bash
# TEMPORARY strip study (1 Dec 2026): fixes A (unseen=0.01) and A+B (+ reward_discount=0.9) with 4 UAVs.
# 100 x 50 m, range 5 and unlimited comms, 100 steps, stride 2, 10 runs (seeds 42+i). The original MH-MCTS at
# stride 2 on these seeds: t23_n4_R5_seed42_trees, t23_n4_Rinf_seed42.
cd /home/bota/repos/mh-dec-mcts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
M="mhmcts:horizon=4,rollout=greedy,stride=2"
P="$M,unseen=0.01 $M,unseen=0.01,reward_discount=0.9"
run() { local tag=$1; shift
  python scripts/run.py configs/swarm_rect.yaml "$@" --n 4 --runs 10 --planners $P --jobs 16 --out results/compare \
    --tag $tag > results/compare/logs/$tag.txt 2>&1 && echo "$(date '+%F %T') done  $tag" || echo "$(date '+%F %T') FAILED $tag"; }
run strip_fix_n4_R5   --setting IGd_BM_R5 &
run strip_fix_n4_Rinf --setting IG_BS_Rinf &
wait
