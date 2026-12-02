# mh-dec-mcts
Hierarchical decentralized MCTS for multi-UAV active sensing and field mapping

    pip install -e ".[dev,plot]"

## Running experiments

Every experiment runs through `scripts/run.py`: a grid of planners × team sizes × settings, with the
same fields, starts and sensor noise for every planner (run i uses seed + i). It saves data only
(`results.json`, `results.npz`, see [docs/results_format.md](docs/results_format.md)) and the tables
in `results.txt`. Figures are drawn afterwards with `scripts/plot.py`, without rerunning. A crashed
run resumes from `<tag>/_partial/` when the same command is run again.

    python scripts/run.py configs/swarm_rect.yaml --setting IGd_BM_R5 --n 4 --out results/compare \
        --tag rect_n4 --planners greedy decmcts:horizon=4,rollout=greedy mhmcts:horizon=4,rollout=greedy
    python scripts/plot.py mission results/compare/rect_n4      # mission, runs and first-seen maps
    python scripts/plot.py paired results/compare/rect_n4       # each planner minus greedy, same runs

Planner specs: `greedy` (the setting's IG / IGd), `ig`, `igd`, `random`, `sweep`, and
`decmcts`, `mhmcts`, `mhgreedy` with `:key=value,...` overrides (e.g. `horizon`, `rollout`, `stride`,
`tile`); see `src/mh_dec_mcts/experiment.py`.

Configs: `swarm.yaml` (50 × 50 m), `swarm_rect.yaml` (100 × 50 m), `swarm_big.yaml` (200 × 100 m),
`swarm_wide.yaml` (400 × 160 m); `paper.yaml` and `pierdicca_fig*.yaml` for the Pierdicca et al. setup.

| script | what for |
|---|---|
| `scripts/run.py` | the runner behind everything |
| `scripts/plot.py` | every figure from saved results (`python scripts/plot.py -h`) |
| `scripts/compare.sh` | greedy vs Dec-MCTS vs MH-MCTS per config × setting × team size |
| `scripts/tune.py` | tune Dec-MCTS / MH-MCTS against greedy, one parameter at a time |
| `scripts/pierdicca.sh` | Pierdicca et al. replica (Figs. 3, 4, 5): checks mapping, baselines and comms |
| `scripts/combine.py` | join consecutive seed blocks of the same conditions into one result |

Paper figures and the numbers behind them, from saved results only:

    python results/compare/paper/make_figures.py   # -> results/compare/paper/*.png, numbers.txt

## Tests

    pytest -q                                   # unit tests
    pytest -m regression tests/regression       # every experiment vs the stored baseline, bit-exact (~1 min)
