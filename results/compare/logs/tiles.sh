#!/usr/bin/env bash
# Tile size study, 100 x 50 m (swarm_rect.yaml), 100 steps, stride 2, 10 runs (seeds 42+i).
# MH-MCTS H4 greedy rollouts at tiles 6.25 / 12.5 m (16x8 / 8x4 regions) only. Greedy, the 25 m (4x2) MH-MCTS and
# Dec-MCTS stride-2 runs on the same seeds already exist (t23_*, report_*). 1 UAV, 4 UAVs range 5 and unlimited.
#   SMOKE=1 SMOKE_OUT=... bash results/compare/logs/tiles.sh
cd /home/bota/repos/mh-dec-mcts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
C=configs/swarm_rect.yaml; L=results/compare/logs; OUT=results/compare; EXTRA=()
if [[ -n "${SMOKE:-}" ]]; then OUT=$SMOKE_OUT; L=$SMOKE_OUT; EXTRA=(--runs 1 --steps 2); fi
M="mhmcts:horizon=4,rollout=greedy,stride=2"
P="$M,tile=6.25 $M,tile=12.5"
run() { local jobs=$1 tag=$2; shift 2; [[ -f $OUT/$tag/results.json ]] && { echo "$(date '+%F %T') have  $tag"; return; }
  echo "$(date '+%F %T') start $tag"
  python scripts/run.py $C "$@" --runs 10 --planners $P --jobs $jobs --out $OUT --tag $tag "${EXTRA[@]}" > $L/$tag.txt 2>&1 \
    && echo "$(date '+%F %T') done  $tag" || echo "$(date '+%F %T') FAILED $tag"; }
run 9 tiles_n4_R5   --setting IGd_BM_R5  --n 4 &
run 9 tiles_n4_Rinf --setting IG_BS_Rinf --n 4 &
run 4 tiles_n1      --setting IGd_BM_R5  --n 1 &
wait
echo "$(date '+%F %T') all done"
