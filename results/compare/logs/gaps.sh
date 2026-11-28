#!/usr/bin/env bash
# Report gaps, core set (stride 1, rectangle, 20 runs, H=4 greedy rollouts unless the spec says):
#   - seed 1042 for what ran on seed 42 only: horizon sweep (H1, H2, H8, H16), full-comms MH
#     ablations, 1-UAV stride variants (each pairs with its report_*_seed1042 folder: plot.py --merge)
#   - H16 seed 42 runs 10-19 (seeds 52+i; scripts/combine.py joins them to the 10 runs of 42+i)
#   - team scaling: 2 UAVs, both settings, both seed sets
#   - 1 UAV at 300 steps (100 steps left 3-6 of 20 runs short of 95 % coverage), both seed sets
#   - Pierdicca Figs. 3 and 4 in the current format (scripts/pierdicca.sh -> results/pierdicca/)
# Not here (prepared for later): square field (swarm.yaml), README tune / horizon sweeps, 8 UAVs.
# Resumable: rerun after a crash; finished runs are kept in <folder>/_partial/.
#   SMOKE=1 SMOKE_OUT=... SMOKE_LOGS=... bash results/compare/logs/gaps.sh   # 1 run x 2 steps each
cd /home/bota/repos/mh-dec-mcts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
C=configs/swarm_rect.yaml; L=${SMOKE_LOGS:-results/compare/logs}; OUT=results/compare; JOBS=11; EXTRA=()
PIER_OUT=results/pierdicca; PIER_EXTRA=()
if [[ -n "${SMOKE:-}" ]]; then OUT=$SMOKE_OUT; PIER_OUT=$SMOKE_OUT/pierdicca; JOBS=16; EXTRA=(--runs 1 --steps 2)
  PIER_EXTRA=(RUNS=1 STEPS=2); fi
D="decmcts:horizon=4,rollout=greedy"; M="mhmcts:horizon=4,rollout=greedy"; H="rollout=greedy"
run() { local tag=$1; shift; [[ -f $OUT/$tag/results.json ]] && { echo "$(date '+%F %T') have  $tag"; return; }
  echo "$(date '+%F %T') start $tag"
  python scripts/run.py "$@" --jobs $JOBS --out $OUT --tag $tag "${EXTRA[@]}" > $L/$tag.txt 2>&1 \
    && echo "$(date '+%F %T') done  $tag" || echo "$(date '+%F %T') FAILED $tag"; }
laneA() {
  run report_n4_R5_H16_seed1042_stride1 $C --setting IGd_BM_R5 --n 4 --seed 1042 --planners greedy decmcts:horizon=16,$H
  run report_n1_steps300_seed1042_stride1 $C --setting IGd_BM_R5 --n 1 --seed 1042 --steps 300 --planners greedy $D $M
}
laneB() {
  run report_n4_R5_H16_seed52_stride1 $C --setting IGd_BM_R5 --n 4 --seed 52 --runs 10 --planners greedy decmcts:horizon=16,$H
  run report_n4_R5_horizon_seed1042_stride1 $C --setting IGd_BM_R5 --n 4 --seed 1042 --planners greedy \
      decmcts:horizon=1,$H decmcts:horizon=2,$H decmcts:horizon=8,$H
  run report_n1_steps300_seed42_stride1 $C --setting IGd_BM_R5 --n 1 --steps 300 --planners greedy $D $M
}
laneC() {
  echo "$(date '+%F %T') start pierdicca figs 3 4"
  env FIGS="3 4" JOBS=$JOBS OUT=$PIER_OUT "${PIER_EXTRA[@]}" bash scripts/pierdicca.sh > $L/pierdicca_fig34.txt 2>&1 \
    && echo "$(date '+%F %T') done  pierdicca figs 3 4" || echo "$(date '+%F %T') FAILED pierdicca figs 3 4"
  run report_n4_Rinf_seed1042_ablations $C --setting IG_BS_Rinf --n 4 --seed 1042 --planners \
      $M,g2_weight=0.5 $M,hl_rollouts=0
  run report_n1_seed1042_strides_extra $C --setting IGd_BM_R5 --n 1 --seed 1042 --planners greedy:stride=8 \
      $D,stride=2 $D,stride=4 $D,stride=8 $D,stride=8,stride_fine=1,stride_cov=0.9 $M,stride=8
  for seed in 42 1042; do
    run report_n2_R5_seed${seed}_stride1   $C --setting IGd_BM_R5  --n 2 --seed $seed --planners greedy $D $M
    run report_n2_Rinf_seed${seed}_stride1 $C --setting IG_BS_Rinf --n 2 --seed $seed --planners greedy $D $M
  done
}
if [[ -n "${SMOKE:-}" ]]; then laneA; laneB; laneC; else laneA & laneB & laneC & wait; fi
echo "$(date '+%F %T') all done"
