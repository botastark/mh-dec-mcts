#!/usr/bin/env bash
# Trimmed schedule (replaces square.sh from 30 Nov 18:55): only the runs the paper needs, 4 and 1 UAVs.
# Square 50 x 50 m field, 100 steps, stride 1, intent exchange as is. Resumable via <folder>/_partial/.
#   A: final comparison  seeds 42+i first; seeds 1042+i only at range 5 (the ~5 % effects)
#   B: tuning, range 5, 4 UAVs, seeds 1000+i, 10 runs (dropped: H8, iterations 20, tile 12.5,
#      done_entropy 0.5, the unlimited-comms and 1-UAV tuning); then the 1-UAV finals
#   C: 400 x 160 m field (started by square.sh; this only waits for it)
cd /home/bota/repos/mh-dec-mcts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SQ=configs/swarm.yaml; L=results/compare/logs; OUT=results/compare
D="decmcts:horizon=4,rollout=greedy"; M="mhmcts:horizon=4,rollout=greedy"
FINAL="greedy decmcts mhmcts $D $M"
TUNE="greedy decmcts:horizon=2,rollout=greedy $D decmcts:horizon=4 $D,stride=2 $D,stride=4 \
  $M $M,hl_rollouts=0 $M,g2_weight=0.5 $M,stride=2"
waitfor() { while pgrep -f "[-]-tag $1( |\$)" > /dev/null; do sleep 60; done; }
run() { local jobs=$1 tag=$2; shift 2; waitfor $tag
  [[ -f $OUT/$tag/results.json ]] && { echo "$(date '+%F %T') have  $tag"; return; }
  echo "$(date '+%F %T') start $tag"
  python scripts/run.py "$@" --jobs $jobs --out $OUT --tag $tag >> $L/$tag.txt 2>&1 \
    && echo "$(date '+%F %T') done  $tag" || echo "$(date '+%F %T') FAILED $tag"; }
laneA() {
  run 12 sq_n4_R5_seed42     $SQ --setting IGd_BM_R5  --n 4 --seed 42   --planners $FINAL
  run 12 sq_n4_Rinf_seed42   $SQ --setting IG_BS_Rinf --n 4 --seed 42   --planners $FINAL
  run 12 sq_n4_R5_seed1042   $SQ --setting IGd_BM_R5  --n 4 --seed 1042 --planners $FINAL
}
laneB() {
  run 12 sq_tune_n4_R5       $SQ --setting IGd_BM_R5  --n 4 --seed 1000 --runs 10 --planners $TUNE
  run 12 sq_n1_seed42        $SQ --setting IGd_BM_R5  --n 1 --seed 42   --planners $FINAL
  run 12 sq_n1_seed1042      $SQ --setting IGd_BM_R5  --n 1 --seed 1042 --planners $FINAL
}
laneC() { waitfor wide_n4_R5_seed42; echo "$(date '+%F %T') wide_n4_R5_seed42 finished"; }
laneA & laneB & laneC & wait
echo "$(date '+%F %T') all done"
