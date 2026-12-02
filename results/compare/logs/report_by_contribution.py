"""All saved runs as plain text, grouped by what each set of runs is for (its contribution).

    python results/compare/logs/report_by_contribution.py   # -> results/compare/logs/runs_by_contribution.txt

Built on build_atlas.py (same groups, metrics and pairing). Per condition, one line:
    avg MSE (mean over runs), Δ vs the group's greedy (and vs a second reference where the section
    names one), final MSE, own-map entropy (bits / cell, average and final), MSE and entropy at
    steps 10 / 25 / 50 / last (mean over runs), late altitude, CPU s / step.
Δ = paired: per-run difference in % of the reference's mean, ± 95 % CI, * Wilcoxon p < 0.05.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import build_atlas  # noqa: E402

READINGS = json.loads((HERE / "readings.json").read_text()) if (HERE / "readings.json").exists() else {}


def load():
    tmp = Path(tempfile.mkdtemp())
    build_atlas.main(tmp)
    rows = json.loads((tmp / "conditions.json").read_text())["rows"]
    curves = {r["id"]: r for r in json.loads((tmp / "curves.json").read_text())["rows"]}
    perrun = json.loads((tmp / "perrun.json").read_text())
    return rows, curves, perrun


ROWS, CURVES, PERRUN = load()


def group(**want):
    """Rows of the one group whose attributes match (substring match for strings)."""
    def ok(r):
        for k, v in want.items():
            x = r.get(k)
            if k in ("seeds", "start") and x != v:
                return False
            if isinstance(v, str) and not (isinstance(x, str) and v in x):
                return False
            if not isinstance(v, str) and x != v:
                return False
        return True
    gs = {}
    for r in ROWS:
        if ok(r):
            gs.setdefault(r["group_id"], []).append(r)
    if len(gs) != 1:
        raise SystemExit(f"{want}: {len(gs)} groups match")
    return next(iter(gs.values()))


def pick(rows, specs):
    out = []
    for s in specs:
        m = [r for r in rows if r["planner"] == s]
        if not m:
            raise SystemExit(f"no {s} in {rows[0]['group']}")
        out.append(m[0])
    return out


def paired(a, b, metric="avg_mse"):
    x = np.array([np.nan if v is None else v for v in PERRUN[a["id"]].get(metric, [])], float)
    y = np.array([np.nan if v is None else v for v in PERRUN[b["id"]].get(metric, [])], float)
    if x.size == 0 or x.size != y.size:
        return None
    d = x - y
    ok = ~np.isnan(d)
    if ok.sum() < 2:
        return None
    ref = y[ok].mean()
    p = stats.wilcoxon(d[ok]).pvalue if np.any(d[ok] != 0) else 1.0
    return 100 * d[ok].mean() / ref, 196 * d[ok].std(ddof=1) / np.sqrt(ok.sum()) / abs(ref), p, int((d[ok] < 0).sum()), int(ok.sum())


def dtxt(t):
    if t is None:
        return "–"
    d, h, p, _, _ = t
    return f"{d:+.1f}±{h:.1f}{'*' if p < 0.05 else ' '}"


def short(p):
    return (p.replace("decmcts:horizon=", "D-MCTS H").replace("mhmcts:horizon=", "MH-MCTS H")
            .replace(",rollout=greedy", "").replace("stride_fine=1,stride_cov=0.9", "adaptive 8->1@90%"))


def at(v, k):
    if v is None or not len(v):
        return None
    k = min(k, len(v) - 1)
    return v[k]


def g(x, f="{:.4f}"):
    return "–" if x is None else f.format(x)


HEAD = (f"{'planner':40s} {'avg MSE':>8s} {'Δ vs greedy':>12s} {'Δ vs REF2':>14s} {'final MSE':>9s} {'Δ final':>12s} "
        f"{'avg H':>6s} {'fin H':>6s} | {'MSE@10':>7s} {'@25':>7s} {'@50':>7s} {'@end':>7s} | {'H@10':>5s} {'@25':>5s} "
        f"{'@50':>5s} {'@end':>6s} | {'alt':>4s} {'CPU':>6s}")


def table(rows, ref2=None, label2=""):
    ref = next((r for r in rows if r["planner"] == r["ref"]), None)
    lines = [HEAD.replace("Δ vs REF2", f"{('Δ vs ' + label2) if label2 else '':>9s}")]
    for r in rows:
        cv = CURVES[r["id"]]
        m, h = cv.get("mse"), cv.get("entropy")
        d1 = paired(r, ref) if ref is not None and r is not ref else None
        d2 = paired(r, ref2) if ref2 is not None and r is not ref2 else None
        f1 = paired(r, ref, "final_mse") if ref is not None and r is not ref else None
        name = short(r["planner"]) + (" (ref)" if r is ref else "") + (" (ref 2)" if r is ref2 else "")
        lines.append(
            f"{name[:40]:40s} {g(r['avg_mse']):>8s} {dtxt(d1):>12s} {dtxt(d2):>14s} {g(r['final_mse'], '{:.2e}'):>9s} "
            f"{dtxt(f1):>12s} {g(r['avg_H'], '{:.3f}'):>6s} {g(r['final_H'], '{:.3f}'):>6s} | "
            f"{g(at(m, 10)):>7s} {g(at(m, 25)):>7s} {g(at(m, 50)):>7s} {g(at(m, 10**6), '{:.1e}'):>7s} | "
            f"{g(at(h, 10), '{:.2f}'):>5s} {g(at(h, 25), '{:.2f}'):>5s} {g(at(h, 50), '{:.2f}'):>5s} "
            f"{g(at(h, 10**6), '{:.3f}'):>6s} | {g(r['alt_late'], '{:.1f}'):>4s} {g(r['cpu'], '{:.2f}'):>6s}")
    return "\n".join(lines)


OUT = []


def say(*xs):
    OUT.extend(xs)


def block(title, rows, ref2=None, label2=""):
    r0 = rows[0]
    say("", f"  -- {title}", f"     {r0['group']}", f"     folders: {', '.join(sorted({f for r in rows for f in r['folders'].split(' + ')}))}",
        "", *("     " + ln for ln in table(rows, ref2, label2).split("\n")))


def section(key, title, question):
    say("", "=" * 120, f"{key}. {title}", "=" * 120, f"Question: {question}")


def reading(key):
    if key in READINGS:
        say("", "  Reading:", *(f"   - {x}" for x in READINGS[key]))


def pooled(name, sets, spec, ref_spec, metric="avg_mse"):
    xs, ys = [], []
    for rows in sets:
        a, b = pick(rows, [spec, ref_spec])
        xs += PERRUN[a["id"]][metric]
        ys += PERRUN[b["id"]][metric]
    x, y = np.array(xs, float), np.array(ys, float)
    d = x - y
    p = stats.wilcoxon(d).pvalue
    return (f"     pooled {len(d)} runs, {name}: {short(spec)} vs {short(ref_spec)}: "
            f"{100 * d.mean() / y.mean():+.1f} ± {196 * d.std(ddof=1) / np.sqrt(len(d)) / y.mean():.1f} %  "
            f"(lower in {(d < 0).sum()}/{len(d)}, p = {p:.4f})")


D, M = "decmcts:horizon=4,rollout=greedy", "mhmcts:horizon=4,rollout=greedy"
CUR = "current"
R5_42 = group(era=CUR, config="swarm_rect", n=4, comms="IGd_BM_R5", seeds="42+i", runs=20, steps=100)
R5_1042 = group(era=CUR, config="swarm_rect", n=4, comms="IGd_BM_R5", seeds="1042+i", steps=100)
RI_42 = group(era=CUR, config="swarm_rect", n=4, comms="IG_BS_Rinf", seeds="42+i", steps=100)
RI_1042 = group(era=CUR, config="swarm_rect", n=4, comms="IG_BS_Rinf", seeds="1042+i", steps=100)
N1_42 = group(era=CUR, config="swarm_rect", n=1, seeds="42+i", steps=100)
N1_1042 = group(era=CUR, config="swarm_rect", n=1, seeds="1042+i", steps=100)

say("ALL RUNS BY CONTRIBUTION", "",
    "Each line: one planner condition, mean over its runs. Δ = paired difference on the same runs (per-run difference in % of",
    "the reference's mean ± 95 % CI; * = Wilcoxon p < 0.05; negative = lower MSE = better). H = entropy of the UAVs' own maps in",
    "bits per cell (1 = unknown). MSE@k / H@k = mean at step k. alt = mean altitude over the last 40 % of steps (m). CPU = s per",
    "step for the team, measured on a loaded machine. Field: 100 x 50 m rectangle unless stated. Current code: stride 1 default.",
    "Planner names: D-MCTS H4 = Dec-MCTS, horizon 4, greedy rollouts; MH-MCTS H4 likewise; greedy = IG (IGd under range 5).")

section("A", "Baseline replication (Pierdicca et al.)",
        "Do mapping, IG / IGd and the sharing variants behave as in the paper? (greedy baselines only; 50 x 50 m field)")
block("Fig. 3: IG vs Random vs Sweep, 1 UAV, Bayes only, 300 steps", group(config="pierdicca_fig3"))
fig4 = [r for r in ROWS if r["config"] == "pierdicca_fig4"]
say("", "  -- Fig. 4: IG with mapping weights x field r (avg MSE; 1 UAV, 100 steps, 20 runs each)", "")
ws = ["equal", "biased", "adaptive"]
say("     " + f"{'weights':10s}" + "".join(f"{'r=' + str(rr):>9s}" for rr in range(6)))
for w in ws:
    cells = []
    for rr in range(6):
        m = [r for r in fig4 if f"{w} weights" in r["group"] and r["field_r"] == rr]
        cells.append(g(m[0]["avg_mse"]) if m else "–")
    say("     " + f"{w:10s}" + "".join(f"{c:>9s}" for c in cells))
say("", "  -- Fig. 5: IGd vs IG per team size, sharing and range (avg MSE; Δ = IGd vs IG, same runs)", "",
    f"     {'n':>3s} {'sharing':8s} {'range':>5s} {'IG':>8s} {'IGd':>8s} {'Δ IGd':>12s}")
for r in ROWS:
    if r["config"] == "pierdicca_fig5" and r["planner"] == "igd":
        ig = next(x for x in ROWS if x["group_id"] == r["group_id"] and x["planner"] == "ig")
        sh = r["group"].split(", ")[1].split(" sharing")[0] if "sharing" in r["group"] else "–"
        rng = r["group"].split("range ")[1].split(",")[0] if "range " in r["group"] else "–"
        say(f"     {r['n']:3d} {sh:8s} {rng:>5s} {g(ig['avg_mse']):>8s} {g(r['avg_mse']):>8s} {dtxt(paired(r, ig)):>12s}")
reading("A")

section("B", "Core comparison: greedy vs Dec-MCTS vs MH-MCTS (stride 1, H4)",
        "Does tree search, and MH's mission-time term + HLP, beat greedy, and in which team setting? Two seed sets.")
for title, rows in (("1 UAV, seeds 42+i", N1_42), ("1 UAV, seeds 1042+i", N1_1042),
                    ("4 UAVs, range 5, seeds 42+i", R5_42), ("4 UAVs, range 5, seeds 1042+i", R5_1042),
                    ("4 UAVs, unlimited comms, seeds 42+i", RI_42), ("4 UAVs, unlimited comms, seeds 1042+i", RI_1042)):
    sel = pick(rows, ["greedy", D, M])
    block(title, sel, sel[1], "D-MCTS")
say("")
for name, sets in (("1 UAV", (N1_42, N1_1042)), ("4 UAVs range 5", (R5_42, R5_1042)), ("4 UAVs unlimited", (RI_42, RI_1042))):
    for spec, ref in ((D, "greedy"), (M, "greedy"), (M, D)):
        say(pooled(name, sets, spec, ref))
reading("B")

section("C", "Planning horizon (Dec-MCTS, 4 UAVs, range 5, seeds 42+i)",
        "Does a longer look-ahead help, and at what cost? (H16: 10 runs, its own group)")
block("H1 / H2 / H4 / H8", pick(R5_42, ["greedy", "decmcts:horizon=1,rollout=greedy", "decmcts:horizon=2,rollout=greedy", D,
                                         "decmcts:horizon=8,rollout=greedy"]))
block("H16 (10 runs)", group(era=CUR, n=4, comms="IGd_BM_R5", runs=10, start="legacy", field_r=5))
reading("C")

section("D", "Planning stride: a speed-up and what it costs",
        "Planning on every s-th cell is s^2 times cheaper: what does it do to MSE, entropy, final map and altitude?")
st = ["greedy", "greedy:stride=2", "greedy:stride=4", "greedy:stride=8", D, D + ",stride=2", D + ",stride=4", D + ",stride=8",
      D + ",stride=8,stride_fine=1,stride_cov=0.9", M, M + ",stride=2", M + ",stride=4", M + ",stride=8"]
sel = pick(R5_42, st)
block("4 UAVs, range 5, seeds 42+i (Δ 2 = vs D-MCTS H4 stride 1)", sel, sel[4], "D-MCTS s1")
sel = pick(R5_1042, ["greedy", "greedy:stride=8", D, D + ",stride=8", M])
block("4 UAVs, range 5, seeds 1042+i", sel, sel[2], "D-MCTS s1")
sel = pick(N1_42, st)
block("1 UAV, seeds 42+i", sel, sel[4], "D-MCTS s1")
reading("D")

section("E", "What in MH-MCTS helps or hurts: mission-time term (g2) and high-level planner (HLP)",
        "Under unlimited comms MH-MCTS loses to Dec-MCTS: which part causes it?")
sel = pick(RI_42, ["greedy", D, M + ",g2_weight=0.5", M, M + ",hl_rollouts=0"])
block("4 UAVs, unlimited comms, seeds 42+i, stride 1 (Δ 2 = vs Dec-MCTS)", sel, sel[1], "D-MCTS")
old = group(folders="rect_n4_rinf_g2_stride8")
block("earlier code, stride 8: full g2 series (Δ 2 = vs g2 weight 0, which is Dec-MCTS run for run)", old,
      next(r for r in old if r["planner"] == M + ",g2_weight=0"), "g2 = 0")
reading("E")

section("F", "Late-mission altitude gap (diagnosis)",
        "Dec-MCTS flies higher than greedy late in a range-5 mission: horizon, stride, reward shape, or greedy flying low?")
sel = pick(R5_42, ["greedy", "decmcts:horizon=1,rollout=greedy", D, D + ",stride=2", D + ",stride=2,log_root=true",
                   D + ",stride=2,reward=variance", D + ",stride=8"])
block("4 UAVs, range 5, seeds 42+i (Δ 2 = vs D-MCTS H4 stride 2)", sel, sel[3], "D s2")
sel = pick(RI_42, ["greedy", D, D + ",stride=2,log_root=true", D + ",stride=2,reward=variance"])
block("4 UAVs, unlimited comms, seeds 42+i (Δ 2 = vs D-MCTS H4 stride 2)", sel, sel[2], "D s2")
sel = pick(N1_42, ["greedy", D, D + ",stride=2", D + ",stride=2,log_root=true", D + ",stride=2,reward=variance"])
block("1 UAV, seeds 42+i (Δ 2 = vs D-MCTS H4 stride 2)", sel, sel[2], "D s2")
# root log: tree vs greedy's move, per mission phase
from mh_dec_mcts.experiment import load_results  # noqa: E402

say("", "  -- Root log (D-MCTS H4 stride 2): share of moves per mission phase, mean over runs and UAVs",
    "     agree = tree takes greedy's move; up / down = share of moves up / down by the tree and by greedy", "")
for f, t in (("t23_n4_R5_seed42_trees", "4 UAVs range 5"), ("t23_n4_Rinf_seed42", "4 UAVs unlimited"), ("t23_n1_seed42", "1 UAV")):
    c = next(c for c in load_results(f"results/compare/{f}")["conditions"] if "log_root" in c["planner"])
    A = {k: np.array([r["curves"][k] for r in c["runs"]]) for k in ("root_agree", "root_up", "greedy_up", "root_down", "greedy_down")}
    say(f"     {t}:   steps   agree  tree-up  greedy-up  tree-down  greedy-down")
    for lo in range(0, 100, 20):
        s_ = slice(lo, lo + 20)
        say(f"     {'':{len(t) + 1}s}  {lo:3d}-{lo + 19:<3d}  {A['root_agree'][:, s_].mean():5.2f}  {A['root_up'][:, s_].mean():7.3f}"
            f"  {A['greedy_up'][:, s_].mean():9.3f}  {A['root_down'][:, s_].mean():9.3f}  {A['greedy_down'][:, s_].mean():11.3f}")
reading("F")

section("G", "Noise floor: same runs, other planning randomness",
        "How large are differences that come from planner randomness alone? (planner_seed k: other tie-breaks / tree samples)")
sel = pick(R5_42, ["greedy", "greedy:planner_seed=1", "greedy:planner_seed=2", D + ",stride=2",
                   D + ",stride=2,planner_seed=1", D + ",stride=2,planner_seed=2"])
block("4 UAVs, range 5, seeds 42+i (Δ 2 = vs D-MCTS H4 stride 2)", sel, sel[3], "D s2")
block("4 UAVs, range 5, seeds 1042+i", pick(R5_1042, ["greedy", "greedy:planner_seed=1", "greedy:planner_seed=2"]))
reading("G")

section("H", "MH with a greedy low level (mhgreedy) and the budget-aware mission time",
        "Can MH's mission-time term work without the tree, and does making it budget-aware (work left when the steps run out) help?")
MHG = ["greedy", "mhgreedy", "mhgreedy:hl_rollouts=0", "mhgreedy:budget=true", "mhgreedy:budget=true,hl_rollouts=0",
       "mhgreedy:budget=true,hl_rollouts=30", "mhgreedy:budget=true,g2_weight=0.5", "mhgreedy:budget=true,g2_weight=2"]
changed = {}
for f in Path("results/compare").glob("budget_*"):
    for c in load_results(f)["conditions"]:
        gch = [r["curves"].get("g2_changed") for r in c["runs"]]
        if gch[0]:
            changed[(f.name, c["planner"])] = float(np.mean(gch))
for title, rows, folder in (("1 UAV, 50 steps", group(era=CUR, n=1, seeds="42+i", steps=50), "budget_n1_steps50"),
                            ("1 UAV, 100 steps", N1_42, "budget_n1_steps100"),
                            ("1 UAV, 200 steps", group(era=CUR, n=1, seeds="42+i", steps=200), "budget_n1_steps200"),
                            ("4 UAVs, range 5, 50 steps", group(era=CUR, n=4, comms="IGd_BM_R5", steps=50), "budget_n4_R5_steps50"),
                            ("4 UAVs, range 5, 100 steps", R5_42, "budget_n4_R5_steps100"),
                            ("4 UAVs, unlimited, 50 steps", group(era=CUR, n=4, comms="IG_BS_Rinf", steps=50), "budget_n4_Rinf_steps50"),
                            ("4 UAVs, unlimited, 100 steps", RI_42, "budget_n4_Rinf_steps100")):
    sel = pick(rows, MHG)
    block(title, sel)
    say("     moves changed by the mission-time term (share of UAV moves): " + ", ".join(
        f"{short(r['planner']).replace('mhgreedy', 'mhg') or 'mhg'} {changed.get((folder, r['planner']), float('nan')):.2f}"
        for r in sel[1:]))
reading("H")

section("I", "MH-then-greedy phase switch",
        "Does handing over to greedy once the field is covered keep MH's result at lower cost?")
sel = pick(R5_42, ["greedy", M + ",stride=2", M + ",stride=2,switch_cov=0.5", M + ",stride=2,switch_cov=0.9"])
block("4 UAVs, range 5, seeds 42+i (Δ 2 = vs MH-MCTS H4 stride 2)", sel, sel[1], "MH s2")
sel = pick(RI_42, ["greedy", M + ",stride=2", M + ",stride=2,switch_cov=0.9"])
block("4 UAVs, unlimited comms, seeds 42+i (Δ 2 = vs MH-MCTS H4 stride 2)", sel, sel[1], "MH s2")
reading("I")

section("J", "Stress scenarios (10 runs each)",
        "Is there a regime where coordination matters more: common start, shorter comms, other field correlation?")
block("common depot start (all UAVs at the SW corner), range 5", group(era=CUR, n=4, start="depot"))
block("comms range 2", group(era=CUR, n=4, comms="IGd_BM_R2"))
block("field r = 3 (finer clusters), range 5", group(era=CUR, n=4, field_r=3))
block("field r = 8 (coarser clusters), range 5", group(era=CUR, n=4, field_r=8))
reading("J")

section("K", "Superseded: earlier code (MCTS stride 8 default) and old-format runs",
        "Kept for the record; the stride-8 default caused the late climb and poor final maps (section D). Not paired with current runs.")
for gid in sorted({r["group_id"] for r in ROWS if not r["era"].startswith("current") and not r["config"].startswith("pierdicca")}):
    rows = [r for r in ROWS if r["group_id"] == gid]
    block(rows[0]["group"].split(" · ")[-1] + f"  [{rows[0]['era']}]", rows)
reading("K")

text = "\n".join(OUT) + "\n"
(HERE / "runs_by_contribution.txt").write_text(text)
print(f"-> {HERE / 'runs_by_contribution.txt'} ({len(OUT)} lines)")
