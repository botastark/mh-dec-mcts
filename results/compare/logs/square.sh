#!/usr/bin/env bash
# Report runs on the default 50 x 50 m field (swarm.yaml), comms range 5 (IGd_BM_R5) and unlimited
# (IG_BS_Rinf), 1 and 4 UAVs, 100 steps, stride 1, intent exchange as is. Plus the large elongated
# field (swarm_wide.yaml) for the field-shape study (the 100 x 50 m rectangle is already done:
# report_* folders). Resumable: rerun after a crash; finished runs are kept in <folder>/_partial/.
#   (1) final:  greedy vs basic (config defaults: H3, random rollouts) and H4 greedy-rollout Dec-MCTS
#               and MH-MCTS; seeds 42+i and 1042+i, 20 runs each
#   (2) tuning: one parameter at a time around H4 greedy rollouts, CPU recorded; seeds 1000+i, 10 runs
#   (3) shape:  400 x 160 m, 4 UAVs range 5, seeds 42+i, 10 runs (MH ~40 s/step there)
#   SMOKE=1 SMOKE_OUT=... SMOKE_LOGS=... bash results/compare/logs/square.sh   # 1 run x 2 steps each
cd /home/bota/repos/mh-dec-mcts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SQ=configs/swarm.yaml; WIDE=configs/swarm_wide.yaml; L=${SMOKE_LOGS:-results/compare/logs}; OUT=results/compare; EXTRA=()
if [[ -n "${SMOKE:-}" ]]; then OUT=$SMOKE_OUT; EXTRA=(--runs 1 --steps 2); fi
D="decmcts:horizon=4,rollout=greedy"; M="mhmcts:horizon=4,rollout=greedy"
FINAL="greedy decmcts mhmcts $D $M"   # decmcts / mhmcts alone = swarm.yaml defaults (H3, random rollouts)
TUNE="greedy decmcts:horizon=2,rollout=greedy $D decmcts:horizon=8,rollout=greedy decmcts:horizon=4 \
  $D,iterations=20 $D,stride=2 $D,stride=4 $M $M,hl_rollouts=0 $M,g2_weight=0.5 $M,tile=12.5 \
  $M,done_entropy=0.5 $M,stride=2"
run() { local jobs=$1 tag=$2; shift 2; [[ -f $OUT/$tag/results.json ]] && { echo "$(date '+%F %T') have  $tag"; return; }
  echo "$(date '+%F %T') start $tag"
  python scripts/run.py "$@" --jobs $jobs --out $OUT --tag $tag "${EXTRA[@]}" > $L/$tag.txt 2>&1 \
    && echo "$(date '+%F %T') done  $tag" || echo "$(date '+%F %T') FAILED $tag"; }
laneA() {  # (1) final, report seeds
  for seed in 42 1042; do
    run 12 sq_n4_R5_seed${seed}   $SQ --setting IGd_BM_R5  --n 4 --seed $seed --planners $FINAL
    run 12 sq_n4_Rinf_seed${seed} $SQ --setting IG_BS_Rinf --n 4 --seed $seed --planners $FINAL
    run 12 sq_n1_seed${seed}      $SQ --setting IGd_BM_R5  --n 1 --seed $seed --planners $FINAL
  done
}
laneB() {  # (2) tuning, its own seeds
  run 12 sq_tune_n4_R5   $SQ --setting IGd_BM_R5  --n 4 --seed 1000 --runs 10 --planners $TUNE
  run 12 sq_tune_n4_Rinf $SQ --setting IG_BS_Rinf --n 4 --seed 1000 --runs 10 --planners $TUNE
  run 12 sq_tune_n1      $SQ --setting IGd_BM_R5  --n 1 --seed 1000 --runs 10 --planners $TUNE
}
laneC() {  # (3) large elongated field
  run 10 wide_n4_R5_seed42 $WIDE --setting IGd_BM_R5 --n 4 --runs 10 --planners greedy $D $M
}
if [[ -n "${SMOKE:-}" ]]; then laneA; laneB; laneC; else laneA & laneB & laneC & wait; fi
echo "$(date '+%F %T') all done"
