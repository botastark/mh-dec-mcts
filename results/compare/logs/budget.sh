#!/usr/bin/env bash
# Budget-aware HLP (Tier 3, item 9): mhgreedy = greedy low level (IG / IGd as the setting's greedy)
# + w lam [T(stay) - T(move)], regions ordered by the HL tree. budget=true: T = work left undone
# when the mission's steps run out (instead of the mean finishing time), so the regions only pull
# while the steps left are too few for them. The budget binds harder in shorter missions and with
# fewer UAVs: mission lengths 50 and 100 (1 UAV also 200). Seed 42 (tuning; test once on 1042),
# 20 runs, each folder paired inside (greedy = reference). Curve g2_changed: share of UAVs per
# step whose move g2 changed.
# Resumable: rerun after a crash; finished runs are kept in <folder>/_partial/.
#   SMOKE=1 SMOKE_OUT=... SMOKE_LOGS=... bash results/compare/logs/budget.sh   # 1 run x 2 steps each
cd /home/bota/repos/mh-dec-mcts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
C=configs/swarm_rect.yaml; L=${SMOKE_LOGS:-results/compare/logs}; OUT=results/compare; JOBS=${JOBS:-30}; EXTRA=()
if [[ -n "${SMOKE:-}" ]]; then OUT=$SMOKE_OUT; JOBS=16; EXTRA=(--runs 1); fi
B="mhgreedy:budget=true"
P="greedy mhgreedy $B mhgreedy:hl_rollouts=0 $B,hl_rollouts=0 $B,hl_rollouts=30 $B,g2_weight=0.5 $B,g2_weight=2"
run() { local tag=$1; shift; [[ -f $OUT/$tag/results.json ]] && { echo "$(date '+%F %T') have  $tag"; return; }
  echo "$(date '+%F %T') start $tag"
  python scripts/run.py "$@" --jobs $JOBS --out $OUT --tag $tag "${EXTRA[@]}" > $L/$tag.txt 2>&1 \
    && echo "$(date '+%F %T') done  $tag" || echo "$(date '+%F %T') FAILED $tag"; }
for steps in 50 100; do
  s=$steps; [[ -n "${SMOKE:-}" ]] && s=2
  run budget_n4_R5_steps$steps   $C --setting IGd_BM_R5  --n 4 --steps $s --planners $P
  run budget_n4_Rinf_steps$steps $C --setting IG_BS_Rinf --n 4 --steps $s --planners $P
  run budget_n1_steps$steps      $C --setting IGd_BM_R5  --n 1 --steps $s --planners $P
done
s=200; [[ -n "${SMOKE:-}" ]] && s=2
run budget_n1_steps200 $C --setting IGd_BM_R5 --n 1 --steps $s --planners $P
echo "$(date '+%F %T') all done"
