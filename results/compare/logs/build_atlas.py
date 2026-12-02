"""Run atlas: every condition of every saved result, its effective parameters, results and paired
difference to greedy on the same runs, and its mean per-step curves. Writes two JSON files
({rows, meta}) for the run-atlas dashboard:

    python results/compare/logs/build_atlas.py OUTDIR    # -> OUTDIR/conditions.json, OUTDIR/curves.json

Groups (pairing): conditions of the current code (stride-1 default, commits 0ae9f5b / fa36950,
checked to reproduce each other run for run) are pooled across folders when they share config,
team size, comms, start, field, run seeds and steps; duplicates of a planner are kept once (and
checked identical). Older folders are their own group. Reference = greedy (Pierdicca: ig).
Metrics per run, then mean over runs: avg MSE = MSE averaged over the steps; final = last step;
entropy = mean of the UAVs' own-map entropy, in bits per cell (legacy folders kept only the team
map: left empty); steps to MSE 0.01 / 0.002 and to 95 % coverage over the runs that reach them;
late altitude = mean over the last 40 % of steps. Paired: per-run difference to the reference,
mean in % of the reference's mean, 95 % CI = 1.96 s.e., Wilcoxon p.
"""

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from mh_dec_mcts.experiment import load_results, parse_spec
from mh_dec_mcts.planning.mh_mcts import MHConfig

CURRENT = {"0ae9f5b", "fa36950"}
MH_KEYS = set(MHConfig.__dataclass_fields__)


def sig(x, n=4):
    if x is None or not np.isfinite(x):
        return None
    return float(f"{x:.{n}g}")


def r1(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 1)


def era_of(res):
    commit = (res["meta"].get("git_commit") or "")[:7]
    if res["schema"] == 0:
        return "legacy (stride 8, old format)"
    if commit in CURRENT:
        return "current (stride 1 default)"
    return f"earlier code ({commit}; MCTS stride 8 default)"


def field_label(cfg, folder):
    if cfg:
        g = cfg["grid"]
        return f"{g['size_x']:g}x{g['size_y']:g} m", int(round(g["size_x"] / g["cell"]) * round(g["size_y"] / g["cell"]))
    return ("50x50 m", 400 * 400) if "square" in folder else ("100x50 m", 400 * 800)


def params(spec, cfg, greedy_kind):
    """Effective planner parameters: the config's sections with the spec's overrides on top."""
    name, over = parse_spec(spec)
    mcts = dict((cfg or {}).get("mcts") or {})
    mh = dict((cfg or {}).get("mh") or {})
    greedy = dict((cfg or {}).get("greedy") or {"stride": 1})
    if cfg is None:  # legacy: stride 8, H from the spec
        mcts.setdefault("stride", 8)
    p = {"family": name if name != "greedy" else f"greedy ({greedy_kind or 'ig'})"}
    if name in ("greedy", "ig", "igd", "mhgreedy"):
        g = {**greedy, **{k: v for k, v in over.items() if k not in MH_KEYS}}
        p["stride"] = int(g.get("stride", 1))
        p["planner_seed"] = int(g.get("planner_seed", 0))
        if name == "mhgreedy":
            m = {**mh, **{k: v for k, v in over.items() if k in MH_KEYS}}
            p.update(g2_weight=m.get("g2_weight", 1.0), hl_rollouts=m.get("hl_rollouts", 10),
                     budget=bool(m.get("budget", False)), tile=m.get("tile", 25.0))
            p["family"] = f"mhgreedy ({greedy_kind or 'ig'})"
    elif name in ("decmcts", "mhmcts"):
        m = {**mcts, **{k: v for k, v in over.items() if k not in MH_KEYS}}
        p.update(horizon=m.get("horizon"), stride=m.get("stride", 1), rollout=m.get("rollout"),
                 iterations=m.get("iterations"), rollouts=m.get("rollouts"),
                 reward=m.get("reward", "entropy"), planner_seed=int(m.get("planner_seed", 0)),
                 switch_cov=m.get("switch_cov"),
                 adaptive=(f"{m['stride']}->{m['stride_fine']} at cov {m.get('stride_cov', 0.9)}"
                           if m.get("stride_fine") else None))
        if name == "mhmcts":
            h = {**mh, **{k: v for k, v in over.items() if k in MH_KEYS}}
            p.update(g2_weight=h.get("g2_weight", 1.0), hl_rollouts=h.get("hl_rollouts", 10), tile=h.get("tile", 25.0))
    return p


def per_run(c, cells):
    rs = c["runs"]
    sc = lambda k: np.array([np.nan if r["scalars"].get(k) is None else r["scalars"][k] for r in rs], float)
    out = {"avg_mse": sc("avg_mse"), "final_mse": sc("final_mse"), "t95": sc("t95"), "cpu": sc("cpu_per_step")}
    if rs[0].get("curves"):
        mse = [np.asarray(r["curves"]["mse"]) for r in rs]
        ent = [np.asarray(r["curves"]["entropy"]) / cells for r in rs]
        alt = [np.asarray(r["curves"]["alt"]) for r in rs]
        out["avg_H"] = np.array([e.mean() for e in ent])
        out["final_H"] = np.array([e[-1] for e in ent])
        for lev in (0.01, 0.002):
            out[f"t_{lev}"] = np.array([float(np.flatnonzero(m <= lev)[0]) if np.any(m <= lev) else np.nan for m in mse])
        k = int(0.6 * len(alt[0]))
        out["alt_late"] = np.array([a[k:].mean() for a in alt])
        out["curves"] = {"mse": np.mean(mse, 0), "entropy": np.mean(ent, 0), "alt": np.mean(alt, 0)}
    else:
        mc = c.get("mean_curves") or {}
        out["curves"] = {"mse": np.asarray(mc["mse"]) if "mse" in mc else None, "entropy": None,
                         "alt": np.asarray(mc["alt"]) if "alt" in mc else None}
        if out["curves"]["alt"] is not None:
            a = out["curves"]["alt"]
            out["alt_late_mean"] = float(a[int(0.6 * len(a)):].mean())
    return out


def ci(x):
    x = x[~np.isnan(x)]
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def paired(x, y):
    d = x - y
    ok = ~np.isnan(d)
    if ok.sum() < 2:
        return None, None, None, None
    p = stats.wilcoxon(d[ok]).pvalue if np.any(d[ok] != 0) else 1.0
    ref = np.nanmean(y[ok])
    return 100 * d[ok].mean() / ref, 100 * ci(d) / abs(ref), p, int(np.sum(d[ok] < 0))


def main(outdir):
    folders = sorted({os.path.dirname(p) for p in glob.glob("results/**/results.json", recursive=True)
                      + glob.glob("results/**/runs*.json", recursive=True)})
    groups, order = {}, []
    for folder in folders:
        res = load_results(folder)
        cfg, era = res["meta"].get("config_resolved"), era_of(res)
        flabel, cells = field_label(cfg, folder)
        name = (cfg or {}).get("name") or Path(str(res["meta"].get("config"))).stem
        for c in res["conditions"]:
            if not c["runs"]:
                continue
            seeds = tuple(r["run_seed"] for r in c["runs"])
            start = ((cfg or {}).get("agents") or {}).get("start", "legacy")
            fr = ((cfg or {}).get("field") or {}).get("r", 5)
            weights = ((cfg or {}).get("run") or {}).get("weights", "adaptive")
            base = (name, c["n"], c["sharing"], c["range"], c.get("setting") or res["meta"].get("setting"),
                    start, fr, weights, c["steps"], seeds)
            key = (era, *base) if era.startswith("current") else (folder, *base)
            if key not in groups:
                groups[key] = {"folders": [], "conds": [], "cfg": cfg, "era": era, "config": name,
                               "field": flabel, "cells": cells, "start": start, "r": fr, "weights": weights}
                order.append(key)
            g = groups[key]
            if folder not in g["folders"]:
                g["folders"].append(folder)
            g["conds"].append((folder, c))

    def rank(key):
        g = groups[key]
        c = g["conds"][0][1]
        era = 0 if g["era"].startswith("current") else 2 if g["era"].startswith("legacy") else 1
        seed = c["runs"][0]["run_seed"] or 0
        return (era, g["config"].startswith("pierdicca"), g["config"], c["n"], str(c.get("setting")), -len(c["runs"]),
                g["start"] != "legacy", g["r"], seed, c["steps"], g["folders"][0])

    order.sort(key=rank)
    rows, curves, perrun = [], [], {}
    for gi, key in enumerate(order):
        g = groups[key]
        c0 = g["conds"][0][1]
        n, sharing, range_, setting, steps = c0["n"], c0["sharing"], c0["range"], c0.get("setting"), c0["steps"]
        setting = setting or (g["cfg"] or {}).get("setting")
        greedy_kind = (((g["cfg"] or {}).get("settings") or {}).get(setting) or {}).get("greedy") if setting else None
        if greedy_kind is None and setting:
            greedy_kind = "igd" if "IGd" in setting else "ig"
        seeds = [r["run_seed"] for r in c0["runs"]]
        if (g["cfg"] or {}).get("compat") == "pierdicca":
            seed_txt = "Pierdicca streams"
        else:
            seed_txt = f"{seeds[0]}+i" if seeds[0] is not None else "n/a (old format)"
        if n == 1:
            comms = "no comms"
        elif setting and "Rinf" in setting:
            comms = f"unlimited comms ({setting})"
        elif setting:
            comms = f"range {range_ if range_ is not None else setting.split('_R')[-1]} ({setting})"
        else:
            comms = f"range {range_}, {sharing} sharing"
        extra = []
        if g["start"] not in ("legacy", "paper"):
            extra.append(f"start {g['start']}")
        if g["r"] != 5:
            extra.append(f"r={g['r']:g}")
        if g["config"].startswith("pierdicca"):
            extra.append(f"{g['weights']} weights")
        if not g["era"].startswith("current"):
            extra.append(Path(g["folders"][0]).name)
        label = (f"{g['config']} {g['field']} · {n} UAV{'s' if n > 1 else ''} · {comms} · seeds {seed_txt} · "
                 f"{len(seeds)} runs · {steps} steps" + (" · " + ", ".join(extra) if extra else ""))
        # one entry per planner (identical duplicates dropped)
        seen, conds = {}, []
        for folder, c in g["conds"]:
            if c["planner"] in seen:
                a = [r["scalars"]["avg_mse"] for r in seen[c["planner"]][1]["runs"]]
                b = [r["scalars"]["avg_mse"] for r in c["runs"]]
                if a == b:
                    seen[c["planner"]][2].append(folder)
                    continue
            entry = [folder, c, [folder]]
            seen.setdefault(c["planner"], entry)
            conds.append(entry)
        stats_ = {id(e[1]): per_run(e[1], g["cells"]) for e in conds}
        ref = next((e for e in conds if e[1]["planner"] == "greedy"), None) or \
            next((e for e in conds if e[1]["planner"] == "ig"), None)
        for k, (folder, c, also) in enumerate(conds):
            s = stats_[id(c)]
            cid = f"g{gi:03d}c{k:02d}"
            row = {"id": cid, "group": label, "group_id": f"g{gi:03d}", "era": g["era"], "folders": " + ".join(also),
                   "config": g["config"], "field": g["field"], "n": n, "comms": comms, "start": g["start"],
                   "field_r": g["r"], "seeds": seed_txt, "runs": len(c["runs"]), "steps": steps,
                   "planner": c["planner"], **params(c["planner"], g["cfg"], greedy_kind)}
            row.update(avg_mse=sig(np.nanmean(s["avg_mse"])), avg_mse_ci=sig(ci(s["avg_mse"]), 2),
                       final_mse=sig(np.nanmean(s["final_mse"])),
                       avg_H=sig(np.nanmean(s["avg_H"])) if "avg_H" in s else None,
                       final_H=sig(np.nanmean(s["final_H"])) if "final_H" in s else None,
                       t95=r1(np.nanmean(s["t95"])) if np.any(~np.isnan(s["t95"])) else None,
                       reached_t95=int(np.sum(~np.isnan(s["t95"]))),
                       cpu=sig(np.nanmean(s["cpu"]), 3))
            for lev, tag in ((0.01, "01"), (0.002, "002")):
                t = s.get(f"t_{lev}")
                row[f"t_mse_{tag}"] = r1(np.nanmean(t)) if t is not None and np.any(~np.isnan(t)) else None
                row[f"reached_{tag}"] = int(np.sum(~np.isnan(t))) if t is not None else None
            row["alt_late"] = r1(np.nanmean(s["alt_late"])) if "alt_late" in s else r1(s.get("alt_late_mean", np.nan))
            row["ref"] = ref[1]["planner"] if ref else None
            for m in ("avg_mse", "final_mse", "avg_H", "final_H"):
                if ref is None or ref[1] is c or m not in s or m not in stats_[id(ref[1])]:
                    row[f"d_{m}"] = row[f"d_{m}_ci"] = row[f"p_{m}"] = None
                    if m == "avg_mse":
                        row["lower"] = None
                    continue
                d, h, p, lower = paired(s[m], stats_[id(ref[1])][m])
                row[f"d_{m}"], row[f"d_{m}_ci"], row[f"p_{m}"] = r1(d), r1(h), sig(p, 2)
                if m == "avg_mse":
                    row["lower"] = lower
            rows.append(row)
            cv = s["curves"]
            curves.append({"id": cid, **{k2: None if v is None else [sig(x) for x in v] for k2, v in cv.items()}})
            perrun[cid] = {m: [None if not np.isfinite(x) else float(x) for x in s[m]]
                           for m in ("avg_mse", "final_mse", "avg_H", "final_H") if m in s}
    cols = ["id", "group_id", "group", "era", "config", "field", "n", "comms", "start", "field_r", "seeds", "runs",
            "steps", "planner", "family", "horizon", "stride", "rollout", "iterations", "rollouts", "g2_weight",
            "hl_rollouts", "tile", "budget", "reward", "planner_seed", "switch_cov", "adaptive", "ref",
            "avg_mse", "avg_mse_ci", "d_avg_mse", "d_avg_mse_ci", "p_avg_mse", "lower", "final_mse", "d_final_mse",
            "d_final_mse_ci", "p_final_mse", "avg_H", "final_H", "d_avg_H", "d_avg_H_ci", "p_avg_H", "d_final_H",
            "d_final_H_ci", "p_final_H", "t_mse_01", "reached_01", "t_mse_002", "reached_002", "t95", "reached_t95",
            "alt_late", "cpu", "folders"]
    extra = sorted({k for r in rows for k in r} - set(cols))
    if extra:
        raise SystemExit(f"columns not listed: {extra}")
    rows = [{k: r.get(k) for k in cols} for r in rows]  # every row: every column, in one order
    code = Path(__file__).read_text()
    meta = [{"label": "build_atlas.py", "value": code, "type": "code", "lang": "python"},
            {"label": "Input", "value": f"{len(folders)} result folders under results/ (results.json, old runs*.json)"}]
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "conditions.json").write_text(json.dumps({"rows": rows, "meta": meta}, allow_nan=False))
    (out / "curves.json").write_text(json.dumps({"rows": curves, "meta": meta}, allow_nan=False))
    (out / "perrun.json").write_text(json.dumps(perrun))  # per condition, per run: for pairing any two
    print(f"{len(rows)} conditions in {len(order)} groups from {len(folders)} folders -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
