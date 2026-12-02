"""Join run.py results of the same conditions on consecutive seed blocks into one result, as if run
with more runs: e.g. 10 runs of seed 42 (runs 42..51) + 10 runs of seed 52 (52..61) = 20 runs of
seed 42. Nothing is rerun.

    python scripts/combine.py results/compare/report_n4_R5_H16_seed42_stride1 \\
        results/compare/report_n4_R5_H16_seed52_stride1 --out results/compare/report_n4_R5_H16_seed42_stride1_20runs

Every RESULT must hold the same conditions (planner, team size, sharing, range, setting) and steps;
the blocks must follow on each other (seed of the next = seed of the previous + its runs).
Writes results.json (+ results.npz, renumbered) and results.txt in --out.
"""

import argparse
import re
import sys
from pathlib import Path

from mh_dec_mcts.experiment import load_arrays, load_results, save_results


def combine(folders: list[Path]) -> tuple[dict, list[dict], dict]:
    """(meta, conditions, arrays) of the joined result."""
    results = [load_results(f) for f in folders]
    first = results[0]
    ids = [c["id"] for c in first["conditions"]]
    conds = [{**c, "runs": []} for c in first["conditions"]]
    arrays: dict = {}
    nxt = None
    for f, res in zip(folders, results):
        if [c["id"] for c in res["conditions"]] != ids:
            raise SystemExit(f"{f}: other conditions than {folders[0]}")
        seeds = [r["run_seed"] for r in res["conditions"][0]["runs"]]
        if nxt is not None and seeds[0] != nxt:
            raise SystemExit(f"{f}: runs start at seed {seeds[0]}, expected {nxt} (consecutive blocks)")
        nxt = seeds[-1] + 1
        offset = len(conds[0]["runs"])
        for c, cc in zip(conds, res["conditions"]):
            if cc["steps"] != c["steps"] or [r["run_seed"] for r in cc["runs"]] != seeds:
                raise SystemExit(f"{f}: {cc['planner']} has other steps or runs")
            c["runs"] += [{**r, "run": offset + r["run"]} for r in cc["runs"]]
        for k, v in load_arrays(f).items():
            m = re.fullmatch(r"(c\d+_r)(\d+)(_.*)|(truth_r)(\d+)", k)
            if m is None:
                raise SystemExit(f"{f}: unexpected array {k}")
            key = (f"{m[1]}{int(m[2]) + offset}{m[3]}" if m[1] else f"{m[4]}{int(m[5]) + offset}")
            arrays[key] = v
    runs = len(conds[0]["runs"])
    meta = {**first["meta"], "runs": runs, "combined_from": [str(f) for f in folders]}
    return meta, conds, arrays


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("results", nargs="+", type=Path, help="run.py output folders, in seed order")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).parent))
    import run

    meta, conds, arrays = combine(args.results)
    save_results(args.out, meta, conds, arrays)
    name = (meta.get("config_resolved") or {}).get("name", "")
    lines = run.tables(conds, meta["runs"], conds[0]["steps"], meta["trap"], name)
    (args.out / "results.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + f"\n-> {args.out}")
    return args.out


if __name__ == "__main__":
    main()
