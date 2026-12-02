"""Paper figures and the numbers behind them, from saved results only (nothing is rerun).

    python results/compare/paper/make_figures.py      # writes results/compare/paper/*.png, numbers.txt

Paired design: run i has the same field, starts and sensor noise for every planner. Differences
are per run, then mean and 95 % CI (1.96 s.e.) over runs; p from the Wilcoxon signed-rank test.
Seed blocks (42+i, 1042+i) of the same condition are pooled. Curves: mean +- std over runs.
Folders still running are read from their _partial/ runs (marked "partial").
"""

import gzip
import hashlib
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]          # results/compare
OUT = Path(__file__).resolve().parent
G, D, M = "greedy", "decmcts:horizon=4,rollout=greedy", "mhmcts:horizon=4,rollout=greedy"
NAME = {G: "Greedy", D: "Dec-MCTS", M: "MH-MCTS", "decmcts": "Dec-MCTS basic", "mhmcts": "MH-MCTS basic"}
COL = {G: "#7a7a7a", D: "#257de0", M: "#f47230"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})

# (field, team, folders pooled); the 100 x 50 m rectangle is the report_* series
FIELDS = {"square": "50 x 50 m", "rect": "100 x 50 m", "wide": "400 x 160 m"}
CONDS = [
    ("square", "4 UAVs, range 5", ["sq_n4_R5_seed42"]),
    ("square", "4 UAVs, unlimited", ["sq_n4_Rinf_seed42"]),
    ("square", "1 UAV", ["sq_n1_seed42", "sq_n1_seed1042"]),
    ("rect", "4 UAVs, range 5", ["report_n4_R5_seed42_strides", "report_n4_R5_seed1042_strides"]),
    ("rect", "4 UAVs, unlimited", ["report_n4_Rinf_seed42_stride1", "report_n4_Rinf_seed1042_stride1"]),
    ("rect", "1 UAV", ["report_n1_seed42_strides", "report_n1_seed1042_stride1"]),
    ("wide", "4 UAVs, range 5", ["wide_n4_R5_seed42"]),
]


# ------------------------------------------------------------------ loading
def _partial(tag: str) -> dict | None:
    """A folder still running: its finished runs from _partial/ (keys as in scripts/run.py)."""
    folder = ROOT / tag
    if not (folder / "_partial").is_dir():
        return None
    spec = {"wide_n4_R5_seed42": ("IGd_BM_R5", "BM", 5, 4, 42, 10, [G, D, M]),
            "sq_n4_Rinf_seed42": ("IG_BS_Rinf", "BS", 16, 4, 42, 20, [G, "decmcts", "mhmcts", D, M])}.get(tag)
    if spec is None:
        return None
    setting, sharing, rng, n, seed, runs, planners = spec
    conds = []
    for p in planners:
        cid = f"{p}|n={n}|sharing={sharing}|range={rng}|setting={setting}"
        rs = []
        for i in range(runs):
            key = hashlib.sha1(f"{cid}|{seed + i}|{(100, 10, 0.01)}".encode()).hexdigest()[:20]
            f = folder / "_partial" / f"{key}.pkl.gz"
            if f.exists():
                r = pickle.load(gzip.open(f))
                rs.append({"run": i, "run_seed": seed + i, "curves": r,
                           "scalars": {"avg_mse": float(np.mean(r["mse"])), "final_mse": r["mse"][-1],
                                       "stall": r["stall"], "cpu_per_step": r["cpu"]}})
        conds.append({"planner": p, "n": n, "runs": rs})
    return {"conditions": conds, "partial": True}


_CACHE: dict[str, dict | None] = {}


def load(tag: str) -> dict | None:
    if tag not in _CACHE:
        f = ROOT / tag / "results.json"
        _CACHE[tag] = json.load(open(f)) if f.exists() else _partial(tag)
    return _CACHE[tag]


def runs_of(tags: list[str], planner: str) -> dict[int, dict]:
    """Runs of `planner` over the pooled folders, by run seed."""
    out = {}
    for t in tags:
        res = load(t)
        if res is None:
            continue
        for c in res["conditions"]:
            if c["planner"] == planner:
                out.update({r["run_seed"]: r for r in c["runs"]})
    return out


def partial(tags):
    return any((load(t) or {}).get("partial") for t in tags)


def paired(tags, planner, key="avg_mse", ref=G):
    """Per-run planner - ref on common runs, in % of ref's mean: (mean, ci, p, wins, n)."""
    a, b = runs_of(tags, planner), runs_of(tags, ref)
    common = sorted(set(a) & set(b))
    if len(common) < 3:
        return None
    x = np.array([a[s]["scalars"][key] for s in common], float)
    y = np.array([b[s]["scalars"][key] for s in common], float)
    d = x - y
    ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    p = stats.wilcoxon(d).pvalue if np.any(d) else 1.0
    return 100 * d.mean() / y.mean(), 100 * ci / y.mean(), p, int(np.sum(d < 0)), len(d)


def curve(tags, planner, key):
    rs = runs_of(tags, planner)
    if not rs:
        return None
    a = np.array([np.asarray(r["curves"][key], float) for r in rs.values()])
    return a.mean(0), a.std(0), len(a)


# ------------------------------------------------------------------ figures
def fig_shape(lines):
    """Headline: avg MSE vs greedy per field and team, Dec-MCTS and MH-MCTS."""
    rows = [(f, t, tags) for f, t, tags in CONDS if runs_of(tags, G)]
    fig, ax = plt.subplots(figsize=(6.2, 0.42 * len(rows) + 1.0))
    ylabels = []
    for k, (f, t, tags) in enumerate(rows):
        y = len(rows) - 1 - k
        ylabels.append((y, f"{FIELDS[f]}  ·  {t}" + ("  (partial)" if partial(tags) else "")))
        for j, p in enumerate((D, M)):
            r = paired(tags, p)
            if r is None:
                continue
            m, ci, pv, wins, n = r
            yy = y + (0.13 if j == 0 else -0.13)
            ax.errorbar(m, yy, xerr=ci, fmt="o", ms=5, color=COL[p], ecolor=COL[p], elinewidth=1.6, capsize=0,
                        mfc=COL[p] if pv < 0.05 else "white", mew=1.6, label=NAME[p] if k == 0 else None)
            cov = np.mean([r["curves"]["coverage_paper"][-1] for r in runs_of(tags, p).values()])
            lines.append(f"{FIELDS[f]:12s} {t:18s} {NAME[p]:9s} cov {100 * cov:5.1f} % avg MSE {m:+6.1f} +- {ci:4.1f} %  "
                         f"p={pv:.3f}  better in {wins}/{n}" + ("  partial" if partial(tags) else ""))
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks([y for y, _ in ylabels], [l for _, l in ylabels])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Average MSE vs greedy, same runs (%; mean ± 95 % CI)   ← better")
    ax.legend(loc="upper right", fontsize=8, title="filled: p < 0.05", title_fontsize=7)
    fig.savefig(OUT / "fig1_shape.png")
    plt.close(fig)


def fig_curves(lines):
    """MSE and coverage per step, 4 UAVs range 5, the three fields."""
    sel = [c for c in CONDS if c[1] == "4 UAVs, range 5"]
    fig, axs = plt.subplots(2, len(sel), figsize=(3.0 * len(sel), 4.6), sharex=True)
    for j, (f, t, tags) in enumerate(sel):
        for i, key in enumerate(("mse", "coverage_paper")):
            ax = axs[i, j]
            for p in (G, D, M):
                c = curve(tags, p, key)
                if c is None:
                    continue
                mu, sd, n = c
                s = np.arange(1, len(mu) + 1)
                ax.plot(s, mu, color=COL[p], lw=1.8, label=f"{NAME[p]} ({n})")
                ax.fill_between(s, np.maximum(mu - sd, 0), mu + sd,
                                color=COL[p], alpha=0.15, lw=0)
            if key == "mse":
                ax.set_ylim(bottom=0)
                ax.set_title(f"{FIELDS[f]}" + (" (partial)" if partial(tags) else ""), fontsize=9, color=INK)
            else:
                ax.set_xlabel("Step")
                ax.set_ylim(0, 1.02)
            if j == 0:
                ax.set_ylabel("MSE" if key == "mse" else "Coverage")
        axs[0, j].legend(fontsize=7, loc="lower left")
    fig.suptitle("4 UAVs, comms range 5 (mean ± std over runs)", fontsize=9, color=INK)
    fig.savefig(OUT / "fig2_curves.png")
    plt.close(fig)


def _readable(p: str) -> str:
    """'decmcts:horizon=4,rollout=greedy,stride=2' -> 'Dec-MCTS  H4, greedy rollouts, stride 2'."""
    if p == G:
        return "Greedy"
    name, _, opts = p.partition(":")
    kv = dict(o.split("=") for o in opts.split(",") if o)
    parts = [f"H{kv.get('horizon', 3)}", "greedy rollouts" if kv.get("rollout") == "greedy" else "random rollouts"]
    if "stride" in kv:
        parts.append(f"stride {kv['stride']}")
    if kv.get("hl_rollouts") == "0":
        parts.append("no HLP")
    if "g2_weight" in kv:
        parts.append(f"weight {kv['g2_weight']}")
    return f"{'Dec-MCTS' if name == 'decmcts' else 'MH-MCTS'}  " + ", ".join(parts)


def fig_cost(lines):
    """Tuning on the square: avg MSE vs greedy, and CPU per step, per candidate."""
    res = load("sq_tune_n4_R5")
    tags = ["sq_tune_n4_R5"]
    rows = []
    for c in res["conditions"]:
        p = c["planner"]
        cpu = float(np.mean([r["scalars"]["cpu_per_step"] for r in c["runs"]]))
        m, ci, pv, wins, n = paired(tags, p) if p != G else (0.0, 0.0, 1.0, 0, len(c["runs"]))
        rows.append((p, cpu, m, ci, pv))
        lines.append(f"tune {_readable(p):48s} cpu {cpu:6.2f} s/step  avg MSE {m:+5.1f} +- {ci:4.1f} %  p={pv:.2f}")
    # greedy first, then Dec-MCTS, then MH-MCTS, each by cost
    rows.sort(key=lambda r: (0 if r[0] == G else 1 if r[0].startswith("dec") else 2, r[1]))
    n = len(rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 0.36 * n + 1.2), sharey=True,
                                 gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.08})
    for k, (p, cpu, m, ci, pv) in enumerate(rows):
        y = n - 1 - k
        col = COL[M] if p.startswith("mh") else COL[D] if p.startswith("dec") else COL[G]
        a1.errorbar(m, y, xerr=ci, fmt="o", ms=5, color=col, elinewidth=1.6)
        a2.barh(y, cpu, 0.62, color=col)
        a2.text(cpu + 0.4, y, f"{cpu:.1f}", va="center", fontsize=7, color=INK2)
    a1.axvline(0, color=INK2, lw=1)
    a1.set_yticks(range(n), [_readable(r[0]) for r in reversed(rows)])
    a1.set_xlim(-4, 4)
    a1.set_xlabel("Avg MSE vs greedy (%; mean ± 95 % CI)\n← better")
    a1.set_title("Error: all within noise", fontsize=9, color=INK, loc="left")
    a2.set_xlabel("CPU per step, 4-UAV team (s)")
    a2.set_xlim(0, max(r[1] for r in rows) * 1.15)
    a2.set_title("Cost: 0.6 to 26 s per step", fontsize=9, color=INK, loc="left")
    for ax in (a1, a2):
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
    fig.suptitle("Tuning on 50 x 50 m, 4 UAVs, range 5 (10 runs, same runs for all)", fontsize=9, color=INK,
                 x=0.02, ha="left")
    fig.savefig(OUT / "fig3_cost.png")
    plt.close(fig)


STRIDE_TAGS = ["report_n4_R5_seed42_strides", "t23_n4_R5_seed42_trees", "t23_n4_R5_seed42_cheap"]


def fig_stride(lines):
    """Stride: avg MSE, final MSE and CPU, 100 x 50 m, 4 UAVs, range 5, seeds 42 (20 runs)."""
    strides = (1, 2, 4, 8)
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.0))
    for p in (G, D, M):
        xs, avg, avg_ci, fin, fin_ci, cpu = [], [], [], [], [], []
        for k, st in enumerate(strides):
            spec = p if st == 1 else (f"{p}:stride={st}" if p == G else f"{p},stride={st}")
            rs = runs_of(STRIDE_TAGS, spec)
            if not rs:
                continue
            m, ci = paired(STRIDE_TAGS, spec)[:2] if spec != G else (0.0, 0.0)
            f = np.array([r["scalars"]["final_mse"] for r in rs.values()]) * 1e4
            c = np.array([r["scalars"]["cpu_per_step"] for r in rs.values()])
            xs.append(k), avg.append(m), avg_ci.append(ci)
            fin.append(f.mean()), fin_ci.append(1.96 * f.std(ddof=1) / np.sqrt(len(f))), cpu.append(c.mean())
            lines.append(f"stride {st} {NAME[p]:9s} avg MSE vs greedy s1 {m:+5.1f} +- {ci:4.1f} %  final MSE "
                         f"{f.mean():5.1f}e-4  cpu {c.mean():5.2f} s/step  ({len(rs)} runs)")
        kw = dict(color=COL[p], lw=1.8, ms=5, marker="o", label=NAME[p])
        axs[0].errorbar(xs, avg, yerr=avg_ci, capsize=0, elinewidth=1.2, **kw)
        axs[1].errorbar(xs, fin, yerr=fin_ci, capsize=0, elinewidth=1.2, **kw)
        axs[2].plot(xs, cpu, **kw)
    axs[0].axhline(0, color=INK2, lw=1)
    titles = ("Average MSE vs greedy at stride 1\n(%; lower = better)", "Final MSE (×10⁻⁴)\n(mean ± 95 % CI)",
              "CPU per step, 4-UAV team (s)\n")
    for ax, t in zip(axs, titles):
        ax.set_xticks(range(len(strides)), [str(s) for s in strides])
        ax.set_xlabel("Stride (plan on every k-th cell)")
        ax.set_title(t, fontsize=8.5, color=INK, loc="left")
        ax.set_axisbelow(True)
    axs[1].set_ylim(bottom=0)
    axs[2].set_ylim(bottom=0)
    axs[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Stride, 100 x 50 m, 4 UAVs, range 5 (20 runs, same runs for all)", fontsize=9, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_stride.png")
    plt.close(fig)


CFG = {"square": "configs/swarm.yaml", "rect": "configs/swarm_rect.yaml", "wide": "configs/swarm_wide.yaml"}
MAP_TAGS = {"square": ["sq_n4_R5_seed42"], "rect": ["report_n4_R5_seed42_strides"], "wide": ["wide_n4_R5_seed42"]}


def first_and_poses(tag: str, planner: str, seed: int):
    """First-seen step per cell (-1: never) and UAV poses of one run, from results.npz or _partial/."""
    res = load(tag)
    for k, c in enumerate(res["conditions"]):
        if c["planner"] != planner:
            continue
        for i, r in enumerate(c["runs"]):
            if r["run_seed"] != seed:
                continue
            if res.get("partial"):
                return np.asarray(r["curves"]["first"]), [[(q.ix, q.iy, q.k) for q in path]
                                                          for path in r["curves"]["poses"]]
            z = np.load(ROOT / tag / "results.npz")
            return z[f"c{k}_r{r['run']}_first"], z[f"c{k}_r{r['run']}_poses"]
    return None


def late_fill(r: dict) -> float:
    """% of the field first seen in columns the team had flown over more than 10 steps before."""
    return 100 * r["curves"]["backfill"][-1]


def first_sight(r: dict) -> float:
    """Mean step at which a cell is first seen (never seen = mission length): area above coverage."""
    cov = np.asarray(r["curves"]["coverage"], float)
    return float(np.sum(1 - cov))


UAV_COLS = ("#e41a1c", "#ff7f00", "#1b9e3e", "#7b3fbf")   # red, orange, green, purple
MAP_TAGS_N1 = {"square": ["sq_n1_seed42"], "rect": ["report_n1_seed42_strides"]}


def _path_cmap(hue: str):
    """One UAV: its hue, light at the first steps to dark at the last."""
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    c = np.array(to_rgb(hue))
    return LinearSegmentedColormap.from_list("p", [0.45 * c + 0.55, c, 0.45 * c])


def fig_firstseen(lines, tags_map=None, out="fig5_firstseen.png", team="4 UAVs, range 5"):
    """First-seen maps and paths: same run for every planner, one row per field."""
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D
    tags_map = tags_map or MAP_TAGS
    from mh_dec_mcts.scenario import load_config, make_lattice
    from mh_dec_mcts.sensing.lattice import Pose
    from mh_dec_mcts.world.grid import Grid

    rows = []
    for f, tags in tags_map.items():
        have = {p: runs_of(tags, p) for p in (G, D, M)}
        have = {p: rs for p, rs in have.items() if rs}
        seeds = sorted(set.intersection(*(set(rs) for rs in have.values())))
        if not seeds:
            continue
        # representative run: greedy's late fill closest to its median over the runs every planner has
        lf = np.array([late_fill(have[G][s]) for s in seeds])
        seed = seeds[int(np.argmin(np.abs(lf - np.median(lf))))]
        rows.append((f, tags[0], seed, list(have)))
    aspect = {"square": 1.0, "rect": 2.0, "wide": 2.5}
    seen_cmap = LinearSegmentedColormap.from_list("seen", ["#3c3c3c", "#dcdcdc"])  # dark: seen early, light: late
    seen_cmap.set_bad("#fff3c4")                                                     # never seen: cream
    n_uav = 1
    fig = plt.figure(figsize=(10.0, sum(3.1 / aspect[f] + 0.55 for f, *_ in rows) + 0.6), layout="constrained")
    sub = fig.subfigures(len(rows), 1, height_ratios=[3.1 / aspect[f] + 0.55 for f, *_ in rows])
    sub = np.atleast_1d(sub)
    for i, (f, tag, seed, planners) in enumerate(rows):
        cfg = load_config(CFG[f])
        grid = Grid(**cfg["grid"])
        lat = make_lattice(grid, cfg["lattice"])
        ds = 4 if f == "wide" else 1
        data = {p: first_and_poses(tag, p, seed) for p in planners}
        seen = np.concatenate([d[0][d[0] >= 0].ravel() for d in data.values()])
        vmax = 100 if f == "wide" else int(np.ceil(np.percentile(seen, 99) / 5) * 5)   # per field: its own time scale
        axs = sub[i].subplots(1, 3)
        im = None
        for j, p in enumerate((G, D, M)):
            ax = axs[j]
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(GRID)
            if p not in data:
                ax.set_aspect(1 / aspect[f])
                ax.text(0.5, 0.5, "still running", ha="center", va="center", transform=ax.transAxes, color=INK2)
                ax.set_title(NAME[p], fontsize=8.5, color=INK, loc="left")
                continue
            first, poses = data[p]
            img = first[::ds, ::ds].astype(float)
            img[img < 0] = np.nan
            im = ax.imshow(img, cmap=seen_cmap, vmin=0, vmax=vmax, origin="upper", interpolation="nearest")
            n_uav = len(poses)
            for a, path in enumerate(poses):
                ij = np.array([grid.xy_to_ij(*lat.xyz(Pose(*map(int, q)))[:2]) for q in path], float) / ds
                xy = ij[:, ::-1]
                lc = LineCollection(np.stack([xy[:-1], xy[1:]], axis=1), cmap=_path_cmap(UAV_COLS[a % 4]),
                                    norm=Normalize(0, len(xy) - 1), linewidths=1.3, capstyle="round")
                lc.set_array(np.arange(len(xy) - 1))
                ax.add_collection(lc)
                ax.plot(*xy[0], "o", ms=4.5, mfc="white", mec=UAV_COLS[a % 4], mew=1.3, clip_on=False, zorder=5)
            ax.set_xlim(-0.5, img.shape[1] - 0.5)
            ax.set_ylim(img.shape[0] - 0.5, -0.5)
            r = runs_of([tag], p)[seed]
            ax.set_title(f"{NAME[p]}\nlate fill {late_fill(r):.1f} %  ·  avg MSE {r['scalars']['avg_mse']:.3f}",
                         fontsize=8, color=INK, loc="left")
            lines.append(f"map {FIELDS[f]:12s} run seed {seed}  {NAME[p]:9s} late fill {late_fill(r):5.1f} %  "
                         f"mean first sight {first_sight(r):5.1f} steps  avg MSE {r['scalars']['avg_mse']:.4f}")
        if im is not None:
            cb = sub[i].colorbar(im, ax=list(axs), shrink=0.9, pad=0.01, aspect=15)
            cb.set_label("cell first seen\nat step", fontsize=7.5)
            cb.ax.tick_params(labelsize=7)
        sub[i].suptitle(f"{FIELDS[f]}  (run seed {seed})" + ("  partial" if partial(tags_map[f]) else ""),
                        fontsize=9, color=INK, x=0.0, ha="left")
    fig.suptitle(f"Where and when each planner first sees the field, {team}: one typical run per field, "
                 "same run for every planner.\nGrey: step at which a cell was first seen (dark = early, light = late; "
                 "cream = never seen). Lines: UAV paths, light at the start (o) to dark at the end.",
                 fontsize=9, color=INK, x=0.0, ha="left")
    if n_uav > 1:
        fig.legend(handles=[Line2D([], [], color=UAV_COLS[a % 4], lw=2, label=f"UAV {a + 1}") for a in range(n_uav)],
                   loc="lower center", ncol=n_uav, fontsize=8, bbox_to_anchor=(0.5, -0.03))
    fig.savefig(OUT / out)
    plt.close(fig)


def fig_myopia(lines):
    """Ground left behind and filled in later, per step, 4 UAVs range 5, all runs."""
    sel = [c for c in CONDS if c[1] == "4 UAVs, range 5"]
    fig, axs = plt.subplots(1, len(sel), figsize=(3.2 * len(sel), 3.0))
    for ax, (f, t, tags) in zip(axs, sel):
        ref = runs_of(tags, G)
        for p in (G, D, M):
            rs = runs_of(tags, p)
            if not rs:
                continue
            a = 100 * np.array([r["curves"]["backfill"] for r in rs.values()])
            mu, sd = a.mean(0), a.std(0)
            st = np.arange(1, len(mu) + 1)
            lab = f"{NAME[p]}: {mu[-1]:.1f} %"
            if p != G:
                common = sorted(set(rs) & set(ref))
                d = np.array([100 * (rs[s]["curves"]["backfill"][-1] - ref[s]["curves"]["backfill"][-1]) for s in common])
                pv = stats.wilcoxon(d).pvalue if np.any(d) else 1.0
                lab += f"  ({d.mean():+.1f}, p = {pv:.2f})"
                lines.append(f"{FIELDS[f]:12s} {NAME[p]:9s} left behind {mu[-1]:5.2f} %  vs greedy {d.mean():+5.2f} +- "
                             f"{1.96 * d.std(ddof=1) / np.sqrt(len(d)):4.2f}  p={pv:.3f}  ({len(d)} runs)"
                             + ("  partial" if partial(tags) else ""))
            else:
                lines.append(f"{FIELDS[f]:12s} {NAME[p]:9s} left behind {mu[-1]:5.2f} %  ({len(a)} runs)")
            ax.plot(st, mu, color=COL[p], lw=1.8, label=lab)
            ax.fill_between(st, np.maximum(mu - sd, 0), mu + sd, color=COL[p], alpha=0.12, lw=0)
        ax.set_title(FIELDS[f] + ("  (partial)" if partial(tags) else ""), fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Step")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=6.5, loc="upper left")
    axs[0].set_ylabel("Field left behind, filled later (%)")
    fig.suptitle("Ground the team flew past and came back for, 4 UAVs, range 5 (mean ± std over runs).\n"
                 "A cell counts once it is first seen more than 10 steps after the team first flew over its column "
                 "(x position); lower = less myopic.\nLegend: value at step 100 and paired difference to greedy "
                 "(percentage points, Wilcoxon p).", fontsize=8.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_myopia.png")
    plt.close(fig)


def fig_firstseen_n1(lines):
    """First-seen maps and path, 1 UAV: same run for every planner, one row per field."""
    fig_firstseen(lines, MAP_TAGS_N1, "fig7_firstseen_1uav.png", "1 UAV")


CASES = [("rect", "report_n1_seed42_strides", 57, "1 UAV"),
         ("rect", "report_n4_R5_seed42_strides", 56, "4 UAVs, range 5")]


def fig_greedy_fails(lines):
    """Selected runs where greedy fails and both tree planners do better: maps, MSE and coverage per step."""
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from mh_dec_mcts.scenario import load_config, make_lattice
    from mh_dec_mcts.sensing.lattice import Pose
    from mh_dec_mcts.world.grid import Grid

    seen_cmap = LinearSegmentedColormap.from_list("seen", ["#3c3c3c", "#dcdcdc"])
    seen_cmap.set_bad("#fff3c4")
    fig = plt.figure(figsize=(12.0, 2.75 * len(CASES) + 0.8), layout="constrained")
    sub = np.atleast_1d(fig.subfigures(len(CASES), 1))
    for i, (f, tag, seed, team) in enumerate(CASES):
        cfg = load_config(CFG[f])
        grid = Grid(**cfg["grid"])
        lat = make_lattice(grid, cfg["lattice"])
        gs = sub[i].add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.75])
        data = {p: first_and_poses(tag, p, seed) for p in (G, D, M)}
        seen = np.concatenate([d[0][d[0] >= 0].ravel() for d in data.values()])
        vmax = int(np.ceil(seen.max() / 10) * 10)
        im = None
        for j, p in enumerate((G, D, M)):
            ax = sub[i].add_subplot(gs[:, j])
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            first, poses = data[p]
            img = first.astype(float)
            img[img < 0] = np.nan
            im = ax.imshow(img, cmap=seen_cmap, vmin=0, vmax=vmax, origin="upper", interpolation="nearest")
            for a, path in enumerate(poses):
                ij = np.array([grid.xy_to_ij(*lat.xyz(Pose(*map(int, q)))[:2]) for q in path], float)
                xy = ij[:, ::-1]
                lc = LineCollection(np.stack([xy[:-1], xy[1:]], axis=1), cmap=_path_cmap(UAV_COLS[a % 4]),
                                    norm=Normalize(0, len(xy) - 1), linewidths=1.3, capstyle="round")
                lc.set_array(np.arange(len(xy) - 1))
                ax.add_collection(lc)
                ax.plot(*xy[0], "o", ms=4.5, mfc="white", mec=UAV_COLS[a % 4], mew=1.3, clip_on=False, zorder=5)
            ax.set_xlim(-0.5, img.shape[1] - 0.5)
            ax.set_ylim(img.shape[0] - 0.5, -0.5)
            r = runs_of([tag], p)[seed]
            cov = r["curves"]["coverage_paper"][-1]
            ax.set_title(f"{NAME[p]}\ncoverage {100 * cov:.0f} %  ·  left behind {late_fill(r):.1f} %\n"
                         f"avg MSE {r['scalars']['avg_mse']:.3f}  ·  final MSE {r['scalars']['final_mse']:.4f}",
                         fontsize=8, color=INK, loc="left")
            lines.append(f"case {FIELDS[f]} {team:16s} seed {seed} {NAME[p]:9s} coverage {100 * cov:5.1f} %  left behind "
                         f"{late_fill(r):5.1f} %  avg MSE {r['scalars']['avg_mse']:.4f}  final MSE {r['scalars']['final_mse']:.5f}")
        cb = sub[i].colorbar(im, ax=sub[i].axes[:3], shrink=0.85, pad=0.01, aspect=15, location="left")
        cb.set_label("cell first seen at step", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
        for k, (key, yl) in enumerate((("mse", "MSE"), ("coverage_paper", "Coverage (%)"))):
            ax = sub[i].add_subplot(gs[k, 3])
            for p in (G, D, M):
                y = np.asarray(runs_of([tag], p)[seed]["curves"][key], float) * (100 if k else 1)
                ax.plot(np.arange(1, len(y) + 1), y, color=COL[p], lw=1.6, label=NAME[p])
            ax.set_ylabel(yl, fontsize=8)
            ax.set_ylim(bottom=0)
            ax.tick_params(labelsize=7)
            if k == 0:
                ax.legend(fontsize=6.5, loc="upper right")
            else:
                ax.set_xlabel("Step", fontsize=8)
        sub[i].suptitle(f"{FIELDS[f]}, {team}, run seed {seed}", fontsize=9, color=INK, x=0.0, ha="left")
    fig.suptitle("Selected runs where greedy fails and both tree planners do better (not typical runs; see text for "
                 "how often this happens).\nGrey: step at which a cell was first seen (dark = early, light = late, "
                 "cream = never seen). Lines: UAV paths, light at the start (o) to dark at the end.",
                 fontsize=9, color=INK, x=0.0, ha="left")
    fig.savefig(OUT / "fig8_greedy_fails.png")
    plt.close(fig)


D2, M2 = f"{D},stride=2", f"{M},stride=2"
MHG, MHG0 = "mhgreedy", "mhgreedy:hl_rollouts=0"
COL.update({D2: COL[D], M2: COL[M], MHG: "#00b894", MHG0: "#d28e05"})
NAME.update({D2: "Dec-MCTS", M2: "MH-MCTS", MHG: "MH regions + greedy low level",
             MHG0: "same, nearest region first (no HLP)"})
R5_42 = ["report_n4_R5_seed42_strides", "t23_n4_R5_seed42_trees", "t23_n4_R5_seed42_cheap"]
RINF_42 = ["report_n4_Rinf_seed42_stride1", "t23_n4_Rinf_seed42"]
N1_42 = ["report_n1_seed42_strides", "t23_n1_seed42"]


def _forest(ax, rows, series, lines, tag):
    """Rows (label, tags, {planner: spec}) x series (key): paired avg MSE vs greedy, mean +- 95 % CI."""
    k = len(series)
    for i, (label, tags, specs) in enumerate(rows):
        y = len(rows) - 1 - i
        for j, key in enumerate(series):
            spec = specs.get(key)
            r = paired(tags, spec) if spec else None
            if r is None:
                continue
            m, ci, pv, wins, n = r
            yy = y + 0.3 * (j - (k - 1) / 2) / max(1, k - 1) * 2 * 0.45
            ax.errorbar(m, yy, xerr=ci, fmt="o", ms=5, color=COL[key], elinewidth=1.6, mew=1.6,
                        mfc=COL[key] if pv < 0.05 else "white")
            lines.append(f"{tag} {label.replace(chr(10), ' '):40s} {NAME[key]:36s} avg MSE {m:+6.1f} +- {ci:4.1f} %  "
                         f"p={pv:.3f}  better in {wins}/{n}")
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)


def fig_scenarios(lines):
    """Comms range and scenario changes, 100 x 50 m, 4 UAVs, trees at stride 2: avg MSE vs greedy."""
    sp = {D2: D2, M2: M2}
    rows = [("Comms range 2\n(10 runs)", ["t23_stress_n4_R2"], sp),
            ("Comms range 5\n(20 runs)", R5_42, sp),
            ("Unlimited comms\n(20 runs)", RINF_42, {D2: f"{D2},log_root=true", M2: M2}),
            ("Range 5, all start\nat one corner (10 runs)", ["t23_stress_depot_n4_R5"], sp),
            ("Range 5, field\ncorrelation r = 3 (10 runs)", ["t23_stress_r3_n4_R5"], {D2: D2}),
            ("Range 5, field\ncorrelation r = 8 (10 runs)", ["t23_stress_r8_n4_R5"], {D2: D2})]
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    _forest(ax, rows, (D2, M2), lines, "scenario")
    ax.axhline(2.5, color=GRID, lw=1.2)
    ax.set_xlabel("Average MSE vs greedy, same runs (%; mean ± 95 % CI)   ← better")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=COL[k], marker="o", lw=0, label=NAME[k]) for k in (D2, M2)],
              loc="upper right", fontsize=8, title="filled: p < 0.05", title_fontsize=7)
    ax.set_title("100 x 50 m, 4 UAVs, H4 greedy rollouts at stride 2, seeds 42+i\n"
                 "Top: comms range. Bottom: other scenario changes at range 5 (field r = 5 and corner starts "
                 "otherwise)", fontsize=8.5, color=INK, loc="left")
    fig.savefig(OUT / "fig9_scenarios.png")
    plt.close(fig)


def fig_horizon(lines):
    """Planning horizon: avg MSE, MSE at step 25 and CPU, 100 x 50 m, 4 UAVs, range 5, seeds 42."""
    tags = ["report_n4_R5_horizon_seed42_stride1", "report_n4_R5_seed42_strides", "report_n4_R5_H16_seed42_stride1"]
    hs = (1, 2, 4, 8, 16)
    xs, avg, aci, early, eci, cpu, ns = [], [], [], [], [], [], []
    for k, h in enumerate(hs):
        spec = f"decmcts:horizon={h},rollout=greedy"
        rs, ref = runs_of(tags, spec), runs_of(tags, G)
        if not rs:
            continue
        common = sorted(set(rs) & set(ref))
        m, ci = paired(tags, spec)[:2]
        d = np.array([rs[s]["curves"]["mse"][24] - ref[s]["curves"]["mse"][24] for s in common])
        y = np.mean([ref[s]["curves"]["mse"][24] for s in common])
        c = np.mean([rs[s]["scalars"]["cpu_per_step"] for s in common])
        xs.append(k), avg.append(m), aci.append(ci), early.append(100 * d.mean() / y)
        eci.append(100 * 1.96 * d.std(ddof=1) / np.sqrt(len(d)) / y), cpu.append(c), ns.append(len(common))
        lines.append(f"horizon H{h:<2d} avg MSE vs greedy {m:+5.1f} +- {ci:4.1f} %  MSE at step 25 {early[-1]:+6.1f} +- "
                     f"{eci[-1]:4.1f} %  cpu {c:5.1f} s/step  ({len(common)} runs)")
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.0))
    kw = dict(color=COL[D], lw=1.8, ms=5, marker="o")
    axs[0].errorbar(xs, avg, yerr=aci, elinewidth=1.2, **kw)
    axs[1].errorbar(xs, early, yerr=eci, elinewidth=1.2, **kw)
    axs[2].plot(xs, cpu, **kw)
    titles = ("Average MSE vs greedy\n(%; lower = better)", "MSE at step 25 vs greedy\n(%; lower = better)",
              "CPU per step, 4-UAV team (s)\n")
    for ax, t in zip(axs, titles):
        ax.set_xticks(xs, [f"H{hs[x]}" + ("\n(10 runs)" if ns[i] < 20 else "") for i, x in enumerate(xs)])
        ax.set_xlabel("Dec-MCTS horizon (moves planned ahead)")
        ax.set_title(t, fontsize=8.5, color=INK, loc="left")
        ax.set_axisbelow(True)
    for ax in axs[:2]:
        ax.axhline(0, color=INK2, lw=1)
    axs[2].set_ylim(bottom=0)
    fig.suptitle("Planning horizon, 100 x 50 m, 4 UAVs, range 5, greedy rollouts, stride 1 (20 runs, seeds 42+i)",
                 fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig10_horizon.png")
    plt.close(fig)


def fig_cheap(lines):
    """Cheaper low level: MH regions + greedy moves vs MH-MCTS, avg MSE vs greedy and CPU."""
    rows = [("4 UAVs, range 2\n(10 runs)", ["t23_stress_n4_R2"], {M2: M2, MHG: MHG}),
            ("4 UAVs, range 5", R5_42, {M2: M2, MHG: MHG, MHG0: MHG0}),
            ("4 UAVs, unlimited", RINF_42, {M2: M2, MHG: MHG, MHG0: MHG0}),
            ("4 UAVs, range 5, all start\nat one corner (10 runs)", ["t23_stress_depot_n4_R5"], {M2: M2, MHG: MHG}),
            ("1 UAV", N1_42, {M2: M2, MHG: MHG, MHG0: MHG0})]
    series = (M2, MHG, MHG0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True,
                                 gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.06})
    _forest(a1, rows, series, lines, "cheap")
    a1.set_xlabel("Average MSE vs greedy (%; mean ± 95 % CI)   ← better")
    for i, (label, tags, specs) in enumerate(rows):
        y = len(rows) - 1 - i
        for j, key in enumerate(series):
            spec = specs.get(key)
            rs = runs_of(tags, spec) if spec else {}
            if not rs:
                continue
            c = np.mean([r["scalars"]["cpu_per_step"] for r in rs.values()])
            yy = y + 0.3 * (j - 1) * 0.9
            a2.barh(yy, c, 0.25, color=COL[key])
            a2.text(c + 0.1, yy, f"{c:.1f}", va="center", fontsize=6.5, color=INK2)
            lines.append(f"cheap {label.replace(chr(10), ' '):40s} {NAME[key]:36s} cpu {c:5.2f} s/step")
    a2.set_xlabel("CPU per step, team (s)")
    a2.grid(axis="y", visible=False)
    a2.set_axisbelow(True)
    from matplotlib.lines import Line2D
    a1.legend(handles=[Line2D([], [], color=COL[k], marker="o", lw=0, label=NAME[k] + (" (stride 2)" if k == M2 else ""))
                       for k in series], loc="lower left", fontsize=7, title="filled: p < 0.05", title_fontsize=7,
              bbox_to_anchor=(0.0, 1.02), ncol=3, frameon=False)
    fig.suptitle("Cheaper low level, 100 x 50 m: MH-MCTS vs MH regions with greedy moves instead of a tree "
                 "(20 runs, seeds 42+i, unless noted)", fontsize=9, color=INK, x=0.01, ha="left", y=1.08)
    fig.savefig(OUT / "fig11_cheap_low_level.png")
    plt.close(fig)


def fig_regions(lines):
    """MH-MCTS regions on each field (current defaults: 25 m tiles), over run 0's true field."""
    from mh_dec_mcts.planning.mh_mcts import Regions
    from mh_dec_mcts.scenario import load_config, make_lattice
    from mh_dec_mcts.world.grid import Grid

    src = {"square": "sq_n4_R5_seed42", "rect": "report_n4_R5_seed42_strides", "wide": "wide_n4_R5_seed42"}
    aspect = {"square": 1.0, "rect": 2.0, "wide": 2.5}
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.4), gridspec_kw={"width_ratios": [1.0, 2.0, 2.5]})
    for ax, (f, tag) in zip(axs, src.items()):
        cfg = load_config(CFG[f])
        grid = Grid(**cfg["grid"])
        lat = make_lattice(grid, cfg["lattice"])
        tile = float(cfg.get("mh", {}).get("tile", 25.0))
        reg = Regions(lat, 1, tile)
        res = load(tag)
        if res.get("partial"):
            truth = np.asarray(res["conditions"][0]["runs"][0]["curves"]["truth"])
        else:
            truth = np.load(ROOT / tag / "results.npz")["truth_r0"]
        ds = 4 if f == "wide" else 1
        ax.imshow(truth[::ds, ::ds], cmap=matplotlib.colors.ListedColormap(["white", "#b5b5b5"]), origin="upper",
                  interpolation="nearest")
        step = reg.per * lat.xy_step
        h, w = truth.shape
        for k in range(1, reg.nrx):
            j = grid.xy_to_ij(lat.x0 + k * step, lat.y0)[1] / ds
            ax.axvline(j, color=COL[M], lw=1.2)
        for k in range(1, reg.nry):
            i = grid.xy_to_ij(lat.x0, lat.y0 + k * step)[0] / ds
            ax.axhline(i, color=COL[M], lw=1.2)
        if reg.n <= 16:
            for r in range(reg.n):
                a, b, c, d = reg.box[r]
                x = lat.x0 + (a + b) / 2 * lat.xy_step
                y = lat.y0 + (c + d) / 2 * lat.xy_step
                i, j = grid.xy_to_ij(x, y)
                ax.text(j / ds, i / ds, str(r), ha="center", va="center", fontsize=8, color=COL[M], fontweight="bold")
        ax.set_xlim(-0.5, w / ds - 0.5)
        ax.set_ylim(h / ds - 0.5, -0.5)
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f"{FIELDS[f]}\n{reg.n} regions ({reg.nrx} x {reg.nry})\nlattice {lat.nx} x {lat.ny} waypoints",
                     fontsize=8.5, color=INK, loc="left")
        lines.append(f"regions {FIELDS[f]:12s} tile {tile:g} m -> {reg.nrx} x {reg.nry} = {reg.n} regions, lattice "
                     f"{lat.nx} x {lat.ny}")
    fig.suptitle("MH-MCTS regions with the settings used in every figure (25 m tiles; the last row or column takes "
                 "what is left). Grey: true field of run 0 (cells = 1).", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig12_regions.png")
    plt.close(fig)


def fig_tiles(lines):
    """Tile size: MH-MCTS avg MSE vs greedy and CPU, 100 x 50 m, stride 2, 10 runs per condition."""
    base = "mhmcts:horizon=4,rollout=greedy,stride=2"
    dec = "decmcts:horizon=4,rollout=greedy,stride=2"
    # new tile runs + the existing 25 m MH-MCTS and Dec-MCTS stride-2 runs on the same seeds
    conds = [("1 UAV", ["tiles_n1", "t23_n1_seed42", "report_n1_seed42_strides"], dec, "#00b894"),
             ("4 UAVs, range 5", ["tiles_n4_R5", "t23_n4_R5_seed42_trees", "report_n4_R5_seed42_strides"], dec, "#7b3fbf"),
             ("4 UAVs, unlimited", ["tiles_n4_Rinf", "t23_n4_Rinf_seed42", "report_n4_Rinf_seed42_stride1"],
              f"{dec},log_root=true", "#d28e05")]
    conds = [c for c in conds if (ROOT / c[1][0] / "results.json").exists() or (ROOT / c[1][0] / "_partial").is_dir()]
    if not conds:
        return
    tiles = [(6.25, "16 x 8"), (12.5, "8 x 4"), (25, "4 x 2")]

    def pair(tags, spec, seeds):
        a, g = runs_of(tags, spec), runs_of(tags, G)
        c = [s for s in seeds if s in a and s in g]
        if len(c) < 3:
            return None
        x = np.array([a[s]["scalars"]["avg_mse"] for s in c])
        y = np.array([g[s]["scalars"]["avg_mse"] for s in c])
        d = x - y
        cpu = np.mean([a[s]["scalars"]["cpu_per_step"] for s in c])
        return (100 * d.mean() / y.mean(), 100 * 1.96 * d.std(ddof=1) / np.sqrt(len(d)) / y.mean(),
                stats.wilcoxon(d).pvalue if np.any(d) else 1.0, int(np.sum(d < 0)), len(d), cpu)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
    off = np.linspace(-0.1, 0.1, len(conds))
    for (label, tags, dspec, col), dx in zip(conds, off):
        seeds = sorted(runs_of(tags[:1], f"{base},tile=6.25"))   # the 10 runs of the new folder
        xs, ms, cis, cpus, fill = [], [], [], [], []
        for k, (t, _) in enumerate(tiles):
            r = pair(tags, base if t == 25 else f"{base},tile={t:g}", seeds)
            if r is None:
                continue
            xs.append(k + dx), ms.append(r[0]), cis.append(r[1]), fill.append(r[2] < 0.05), cpus.append(r[5])
            lines.append(f"tiles {label:18s} tile {t:5g} m  MH-MCTS avg MSE vs greedy {r[0]:+6.1f} +- {r[1]:4.1f} %  "
                         f"p={r[2]:.3f}  better in {r[3]}/{r[4]}  cpu {r[5]:5.2f} s/step")
        a1.plot(xs, ms, color=col, lw=1.6, label=label)
        for x, m, ci, f in zip(xs, ms, cis, fill):
            a1.errorbar(x, m, yerr=ci, fmt="o", ms=5, color=col, elinewidth=1.3, mfc=col if f else "white", mew=1.5)
        d = pair(tags, dspec, seeds)
        if d is not None:
            a1.axhline(d[0], color=col, lw=1.0, ls="--", alpha=0.8)
            lines.append(f"tiles {label:18s} Dec-MCTS (no regions) avg MSE vs greedy {d[0]:+6.1f} +- {d[1]:4.1f} %  "
                         f"p={d[2]:.3f}  ({d[4]} runs)")
        a2.plot([x - dx for x in xs], cpus, color=col, lw=1.6, marker="o", ms=5, label=label)
    a1.axhline(0, color=INK2, lw=1)
    labels = [f"{t:g} m\n{n} regions" for t, n in tiles]
    for ax in (a1, a2):
        ax.set_xticks(range(len(tiles)), labels)
        ax.set_xlabel("MH-MCTS tile size (regions on 100 x 50 m)")
        ax.set_axisbelow(True)
    a1.set_title("Average MSE vs greedy (%; mean ± 95 % CI; lower = better)\n"
                 "filled: p < 0.05; dashed: Dec-MCTS, no regions", fontsize=8.5, color=INK, loc="left")
    a2.set_title("CPU per step, team (s)\n", fontsize=8.5, color=INK, loc="left")
    a2.set_ylim(bottom=0)
    a1.legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Tile size, 100 x 50 m, MH-MCTS H4 greedy rollouts at stride 2, 100 steps, 10 runs per condition "
                 "(seeds 42+i, same runs for every planner)", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig13_tiles.png")
    plt.close(fig)


def fig_strip_replay(lines):
    """Steps 55-62 of the 1-UAV MH-MCTS run of Figure 7 (100 x 50 m, run seed 42): belief entropy, regions,
    footprint, the low-level plan (intent) and the high-level order."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    from mh_dec_mcts.planning.information import binary_entropy
    from mh_dec_mcts.planning.mh_mcts import Regions
    from mh_dec_mcts.scenario import load_config, make_lattice
    from mh_dec_mcts.sensing.lattice import Pose
    from mh_dec_mcts.world.grid import Grid

    f = ROOT / "strip_replay" / "trace_mh_n1_seed42.npz"
    if not f.exists():
        return
    z = np.load(f, allow_pickle=True)
    log, first = z["log"], z["first"]
    cfg = load_config(CFG["rect"])
    grid = Grid(**cfg["grid"])
    lat = make_lattice(grid, cfg["lattice"])
    reg = Regions(lat, 1, 25.0)
    ds = 4
    strip = (first < 0)[::ds, ::ds]
    cmap = LinearSegmentedColormap.from_list("H", ["#f4f4f4", "#3a3a3a"])  # light: certain, dark: 1 bit
    names = {(0, 1, 0): "north", (0, -1, 0): "south", (1, 0, 0): "east", (-1, 0, 0): "west", (0, 0, 1): "up",
             (0, 0, -1): "down", (0, 0, 0): "stay"}
    steps = range(55, 63)
    fig, axs = plt.subplots(2, 4, figsize=(13.0, 4.6), layout="constrained")

    def px(ix, iy):
        x, y, _ = lat.xyz(Pose(ix, iy, 0))
        i, j = grid.xy_to_ij(x, y)
        return j / ds, i / ds

    for ax, t in zip(axs.ravel(), steps):
        rec = log[t]
        b = rec["belief"].astype(float)
        im = ax.imshow(binary_entropy(b), cmap=cmap, vmin=0, vmax=1, origin="upper", interpolation="nearest")
        ax.contour(strip, levels=[0.5], colors=COL[M], linewidths=1.2)
        step = reg.per * lat.xy_step
        for k in range(1, reg.nrx):
            ax.axvline(grid.xy_to_ij(lat.x0 + k * step, lat.y0)[1] / ds, color=INK2, lw=0.8)
        for k in range(1, reg.nry):
            ax.axhline(grid.xy_to_ij(lat.x0, lat.y0 + k * step)[0] / ds, color=INK2, lw=0.8)
        for r in range(reg.n):
            a_, b_, c_, d_ = reg.box[r]
            jx, iy_ = px((a_ + b_) / 2, (c_ + d_) / 2)
            op = r in rec["open"]
            ax.text(jx, iy_, f"{r}\n{rec['mean_entropy'][r]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="#7b3fbf" if op else INK2, fontweight="bold" if op else "normal", clip_on=True)
        pose = rec["pose"]
        i0, i1, j0, j1 = lat.footprint(Pose(*pose))
        ax.add_patch(Rectangle((j0 / ds - 0.5, i0 / ds - 0.5), (j1 - j0) / ds, (i1 - i0) / ds, fill=False,
                               ec="#00b894", lw=1.2))
        path = [pose] + [tuple(q) for q in rec["intent"]]
        xy = np.array([px(q[0], q[1]) for q in path])
        ax.plot(xy[:, 0], xy[:, 1], "-", color="#e41a1c", lw=1.4)
        ax.plot(xy[1:, 0], xy[1:, 1], "o", ms=2.5, color="#e41a1c")
        ax.plot(*xy[0], "o", ms=5, mfc="white", mec="#e41a1c", mew=1.4)
        nxt = log[t + 1]["pose"]
        took = names.get((nxt[0] - pose[0], nxt[1] - pose[1], nxt[2] - pose[2]), "?")
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
        ax.set_xlim(px(12, 0)[0], b.shape[1] - 0.5)
        ax.set_ylim(b.shape[0] - 0.5, -0.5)
        ax.set_title(f"step {t}: takes {took}; HLP order {rec['order']}", fontsize=8, color=INK, loc="left")
        mv = {names.get((k[0] - pose[0], k[1] - pose[1], k[2] - pose[2]), "?"): v for k, v in rec["moves"].items()}
        for nm in ("north", "west"):
            if nm in mv:
                g1, g2, n, tr, wk, ln = mv[nm]
                lines.append(f"strip step {t} {nm:5s} f {g1 + g2:6.0f} = g1 {g1:5.0f} + g2 {g2:+6.0f} (travel {tr:+5.0f}, "
                             f"work {wk:+5.0f}, length {ln:+5.0f}); took {took}; order {rec['order']}; "
                             f"intent {rec['intent']}")
    cb = fig.colorbar(im, ax=axs, shrink=0.7, pad=0.01)
    cb.set_label("cell entropy (bits)", fontsize=8)
    fig.suptitle("Why the strip is left: steps 55-62 of the 1-UAV MH-MCTS run of Figure 7 (east part of 100 x 50 m). "
                 "Grey: belief entropy (dark = unseen, 1 bit). Orange outline: cells never seen by the end.\n"
                 "Region number and mean entropy (purple bold = open, grey = closed at <= 0.3). Green: current footprint. "
                 "Red: the low-level plan (4 moves) from the UAV (o).", fontsize=8.5, color=INK, x=0.0, ha="left")
    fig.savefig(OUT / "fig14_strip_replay.png")
    plt.close(fig)


def fig_fix_1uav(lines):
    """TEMPORARY strip study: the two fixes with 1 UAV (100 x 50 m, range 5, stride 1, seeds 42-51): coverage,
    altitude and MSE per step, and the altitude levels used."""
    m = "mhmcts:horizon=4,rollout=greedy"
    tags = ["strip_fix_n1", "report_n1_seed42_strides", "report_n1_seed1042_stride1"]
    if not (ROOT / "strip_fix_n1" / "results.json").exists():
        return
    variants = [("original", m, "#7a7a7a"), ("A: region open while unseen", f"{m},unseen=0.01", "#7b3fbf"),
                ("B: discount 0.9", f"{m},reward_discount=0.9", "#d28e05"),
                ("A + B", f"{m},unseen=0.01,reward_discount=0.9", "#00b894")]
    ref = runs_of(tags, m)
    seeds = sorted(runs_of(["strip_fix_n1"], f"{m},unseen=0.01"))
    tag_of = {s: ("report_n1_seed42_strides" if s < 1000 else "report_n1_seed1042_stride1") for s in seeds}
    fig, axs = plt.subplots(1, 4, figsize=(14.0, 3.3), gridspec_kw={"width_ratios": [1, 1, 1, 0.8]})
    st = np.arange(1, 101)
    w = 0.2
    for j, (name, spec, col) in enumerate(variants):
        rs = runs_of(tags, spec)
        cov = 100 * np.array([rs[s]["curves"]["coverage_paper"] for s in seeds])
        alt = np.array([rs[s]["curves"]["alt"] for s in seeds])
        d = np.array([rs[s]["curves"]["mse"] for s in seeds]) - np.array([ref[s]["curves"]["mse"] for s in seeds])
        axs[0].plot(st, cov.mean(0), color=col, lw=1.8, label=name)
        axs[1].plot(st, alt.mean(0), color=col, lw=1.6, label=name)
        if spec != m:
            mu, ci = d.mean(0), 1.96 * d.std(0, ddof=1) / np.sqrt(len(seeds))
            axs[2].plot(st, mu, color=col, lw=1.6, label=name)
            axs[2].fill_between(st, mu - ci, mu + ci, color=col, alpha=0.12, lw=0)
        # altitude levels of the moves (from the paths)
        levels = []
        for s in seeds:
            tag = "strip_fix_n1" if spec != m else tag_of[s]
            _, poses = first_and_poses(tag, spec, s)
            levels += [int(q[2]) for q in np.asarray(poses)[0][1:]]
        share = np.bincount(levels, minlength=6) / len(levels)
        axs[3].bar(np.arange(6) + (j - 1.5) * w, 100 * share, w * 0.9, color=col)
        lines.append(f"fix1 {name:28s} coverage@51 {cov.mean(0)[50]:5.1f}% @100 {cov.mean(0)[-1]:5.1f}%  mean alt "
                     f"{alt.mean():4.1f} m  levels % {np.round(100 * share).astype(int).tolist()}")
    axs[2].axhline(0, color=INK2, lw=1)
    axs[0].set_title("Coverage (%)", fontsize=8.5, color=INK, loc="left")
    axs[1].set_title("UAV altitude (m)", fontsize=8.5, color=INK, loc="left")
    axs[2].set_title("MSE minus original's MSE, same runs\n(mean ± 95 % CI; below 0 = better)", fontsize=8.5,
                     color=INK, loc="left")
    axs[3].set_title("Altitude levels used (% of moves)", fontsize=8.5, color=INK, loc="left")
    for ax in axs[:3]:
        ax.set_xlabel("Step")
    axs[0].set_ylim(0, 102)
    axs[3].set_xticks(range(6), [f"{2 * (k + 1) * 3.125:g}" for k in range(6)], fontsize=7.5)
    axs[3].set_xlabel("Footprint side (m), levels 0-5")
    axs[0].legend(fontsize=7, loc="lower right")
    for ax in axs:
        ax.set_axisbelow(True)
    fig.suptitle("Fixes for the unseen strip, MH-MCTS, 100 x 50 m, 1 UAV, range 5, stride 1, 10 runs (seeds 42-51, "
                 "same runs for every variant)", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig15_fix_1uav.png")
    plt.close(fig)


def fig_fix_paths(lines, variants=None, cases=None, out="fig16_fix_paths.png"):
    """TEMPORARY strip study: first-seen maps and paths, 1 UAV, a run fix A covers fully (seed 44) next to one it
    does not (seed 46): original, A, A + B (or the given variants and cases)."""
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from mh_dec_mcts.scenario import load_config, make_lattice
    from mh_dec_mcts.sensing.lattice import Pose
    from mh_dec_mcts.world.grid import Grid

    if not (ROOT / "strip_fix_n1" / "results.json").exists():
        return
    m = "mhmcts:horizon=4,rollout=greedy"
    variants = variants or [("original", m, "report_n1_seed42_strides"),
                            ("A: region open while unseen", f"{m},unseen=0.01", "strip_fix_n1"),
                            ("A + B", f"{m},unseen=0.01,reward_discount=0.9", "strip_fix_n1")]
    cases = cases or [(44, "fix A covers the field"), (46, "fix A still misses ground")]
    cfg = load_config(CFG["rect"])
    grid = Grid(**cfg["grid"])
    lat = make_lattice(grid, cfg["lattice"])
    seen_cmap = LinearSegmentedColormap.from_list("seen", ["#3c3c3c", "#dcdcdc"])
    seen_cmap.set_bad("#fff3c4")
    nv = len(variants)
    fig, axs = plt.subplots(len(cases), nv, figsize=(4.4 * nv, 2.6 * len(cases) + 0.9), layout="constrained",
                            squeeze=False)
    im = None
    for i, (seed, why) in enumerate(cases):
        for j, (name, spec, tag) in enumerate(variants):
            ax = axs[i, j]
            first, poses = first_and_poses(tag, spec, seed)
            img = first.astype(float)
            img[img < 0] = np.nan
            im = ax.imshow(img, cmap=seen_cmap, vmin=0, vmax=100, origin="upper", interpolation="nearest")
            path = np.asarray(poses)[0]
            ij = np.array([grid.xy_to_ij(*lat.xyz(Pose(*map(int, q)))[:2]) for q in path], float)
            xy = ij[:, ::-1]
            lc = LineCollection(np.stack([xy[:-1], xy[1:]], axis=1), cmap=_path_cmap("#e41a1c"),
                                norm=Normalize(0, len(xy) - 1), linewidths=0.5 + 0.7 * path[1:, 2], capstyle="round")
            lc.set_array(np.arange(len(xy) - 1))
            ax.add_collection(lc)
            ax.plot(*xy[0], "o", ms=5, mfc="white", mec="#e41a1c", mew=1.4, clip_on=False, zorder=5)
            ax.set_xlim(-0.5, img.shape[1] - 0.5)
            ax.set_ylim(img.shape[0] - 0.5, -0.5)
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            r = runs_of([tag], spec)[seed]
            cov = r["curves"]["coverage_paper"][-1]
            alt = r["scalars"]["altitude"]
            sw = r["scalars"].get("switch_step")
            if sw is not None:  # the guard's take-over: mark the pose
                gx = xy[min(sw, len(xy) - 1)]
                ax.plot(*gx, "s", ms=6, mfc="#257de0", mec="white", mew=1.0, zorder=6)
            ax.set_title(f"{name}  ·  seed {seed}\ncoverage {100 * cov:.1f} %  ·  alt {alt:.1f} m  ·  "
                         f"avg MSE {r['scalars']['avg_mse']:.3f}  ·  final {r['scalars']['final_mse']:.4f}"
                         + (f"\nguard from step {sw} (blue square)" if sw is not None else ""), fontsize=7.5,
                         color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(why, fontsize=8.5, color=INK)
            un = first < 0
            if un.any():
                ii, jj = np.nonzero(un)
                xs = lat.x0 + jj * grid.cell
                ys = lat.y0 + grid.size_y - ii * grid.cell
                where = f"x {xs.min():.0f}..{xs.max():.0f} m, y {ys.min():.0f}..{ys.max():.0f} m"
            else:
                where = "-"
            lines.append(f"fixpath seed {seed} {name:28s} coverage {100 * cov:5.1f}%  unseen {100 * un.mean():4.1f}% at "
                         f"{where}  alt {alt:.1f} m  avg MSE {r['scalars']['avg_mse']:.4f}")
    cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.01)
    cb.set_label("cell first seen at step", fontsize=8)
    fig.suptitle("1 UAV, 100 x 50 m, MH-MCTS: path (light at the start o, dark at the end; thicker = higher) over the "
                 "step each cell was first seen (dark = early, light = late, cream = never seen)",
                 fontsize=9, color=INK, x=0.0, ha="left")
    fig.savefig(OUT / out)
    plt.close(fig)


def fig_guard_paths(lines):
    """TEMPORARY strip study: the worst seeds of the coverage-guard variants, all fixes side by side."""
    if not (ROOT / "strip_guard_n1" / "results.json").exists():
        return
    m = "mhmcts:horizon=4,rollout=greedy"
    variants = [("original", m, "report_n1_seed42_strides"),
                ("A", f"{m},unseen=0.01", "strip_fix_n1"),
                ("A + B", f"{m},unseen=0.01,reward_discount=0.9", "strip_fix_n1"),
                ("guard", f"{m},guard=5", "strip_guard_n1"),
                ("guard + A2 + deadline", f"{m},guard=5,unseen=0.01,work=entropy,deadline=true", "strip_guard_n1")]
    cases = [(45, "worst seed for guard"), (44, "worst seed for guard + A2 + deadline")]
    fig_fix_paths(lines, variants, cases, "fig17_guard_paths.png")


def fig_deadline_paths(lines):
    """TEMPORARY strip study: the worst seeds of the deadline variants (no guard), paths as Figure 16."""
    if not (ROOT / "strip_deadline_n1" / "results.json").exists():
        return
    m = "mhmcts:horizon=4,rollout=greedy"
    variants = [("original", m, "report_n1_seed42_strides"),
                ("A", f"{m},unseen=0.01", "strip_fix_n1"),
                ("deadline", f"{m},deadline=true", "strip_deadline_n1"),
                ("A + deadline", f"{m},unseen=0.01,deadline=true", "strip_deadline_n1"),
                ("A2 + deadline", f"{m},unseen=0.01,work=entropy,deadline=true", "strip_deadline_n1")]
    cases = [(49, "worst seed for deadline and A + deadline"), (43, "worst seed for A2 + deadline")]
    fig_fix_paths(lines, variants, cases, "fig18_deadline_paths.png")


if __name__ == "__main__":
    lines = []
    for f in (fig_shape, fig_curves, fig_cost, fig_stride, fig_firstseen, fig_myopia, fig_firstseen_n1, fig_greedy_fails, fig_scenarios, fig_horizon, fig_cheap, fig_regions, fig_tiles, fig_strip_replay, fig_fix_1uav, fig_fix_paths, fig_guard_paths, fig_deadline_paths):
        lines.append(f"== {f.__doc__.splitlines()[0]}")
        f(lines)
    (OUT / "numbers.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
