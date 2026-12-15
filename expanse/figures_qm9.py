# drift/figures_qm9.py
'''
Figures over the budget-matched rows written by expanse.evaluate_qm9. Runs are qm9_<arm>_s<seed>
from jobs/qm9.sh factorial, the method without an arm token, and af_w10_s<seed> from
jobs/qm9.sh actflow.

python -m expanse.figures_qm9 panel
python -m expanse.figures_qm9 factorial
python -m expanse.figures_qm9 rejection
python -m expanse.figures_qm9 iters
python -m expanse.figures_qm9 budget
python -m expanse.figures_qm9 cost
python -m expanse.figures_qm9 scaling
python -m expanse.figures_qm9 space [--rebuild]
python -m expanse.figures_qm9 audit
python -m expanse.figures_qm9 table
python -m expanse.figures_qm9 all
'''
import collections
import json
import re
import sys

import numpy as np
import torch
import yaml
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

from expanse.figures import (C_ABL_NP, CAP, EXP, FIG, LW, ROOT, STYLE, bar, finish, fmt, frame,
                           grid, handles, inset_legend, log_mean, log_welch, mean_sd,
                           panel_title, rows_needed, series, set_style)

QM9 = EXP / "qm9"
RES = EXP / "results" / "qm9"
SHARDS = "qm9_budget*.json"
SPACE_CACHE = RES / "space_cache.npz"

NFE_BUDGET = 16000
LOW_NFE = (1, 4)
MATCH_NFE = 4
IT = 100
TEACHER_NFE = 100
ITER_TICKS = (0, 50, 100, 150, 200)

# Arm name and run-name prefix. Every prefix is distinct, so a run matches one arm.
ARMS = (
    ("Expanse", "qm9_s"),
    ("Endpoint", "qm9_end_s"),
    ("No mixture", "qm9_probe_s"),
    ("Rec-F", "qm9_rec_s"),
    ("Rec-F + mixture", "qm9_recmix_s"),
    ("Expanse Priming", "prime_s"),
    ("Rec-F (Priming)", "prime_rec_s"),
    ("Expanse Flow", "flow_s"),
    ("Rec-F (flow, 1 step)", "flow_rec_s"),
    ("ActFlow", "af_w10_s"),
)
ITER_ARMS = ("Expanse", "Endpoint", "Rec-F", "ActFlow", "ActFlow (100 NFE)")
BUDGET_ARMS = ("Rec-F", "ActFlow", "Expanse")
TABLE_ARMS = ("Rec-F", "Expanse", "Rec-F (Priming)", "Expanse Priming",
              "Rec-F (flow, 1 step)", "Expanse Flow", "ActFlow", "ActFlow (100 NFE)")

# key: (axis label, scale, title)
KEYS = {
    "cov0.2": (r"Clusters ($\tau$=0.2)", 1.0, "Discovery"),
    "cov0.3": (r"Clusters ($\tau$=0.3)", 1.0, "Fine discovery"),
    "new_total": ("New clusters", 1.0, "Novelty"),
    "sample_val": ("Validity (%)", 100.0, "Validity"),
    "outside": ("Outside reference (%)", 100.0, "Outside reference"),
    "ref_frac": ("Reference packing hit (%)", 100.0, "Known chemistry"),
    "fixn_vendi": ("Vendi (n = %d)", 1.0, "Diversity"),
    "nfe_per_valid": ("NFE per valid molecule", 1.0, "Cost"),
    "valid_per_s": ("Valid molecules / s", 1.0, "Throughput"),
}
ALL_KEYS = ("cov0.2", "new_total", "sample_val", "outside", "ref_frac", "fixn_vendi",
            "nfe_per_valid", "valid_per_s")
CORE_KEYS = ("cov0.2", "new_total", "sample_val", "ref_frac", "outside", "fixn_vendi",
             "nfe_per_valid")

LOG_KEYS = {"nfe_per_valid", "valid_per_s"}

SPACE_RUNS = {"ActFlow": ("af_w10_s0", MATCH_NFE),
              "ActFlow (100 NFE)": ("af_w10_s0", 100),
              "Expanse": ("qm9_s0", MATCH_NFE)}


# ------------------------------------------------------------------- loading

_NUM_ITERS = {}


def num_iters(run):
    if run not in _NUM_ITERS:
        p = QM9 / run / "args.yaml"
        n = -1
        if p.exists():
            try:
                n = int(yaml.safe_load(p.read_text()).get("num_iters", -1))
            except Exception:
                n = -1
        _NUM_ITERS[run] = n
    return _NUM_ITERS[run]


def read_cells():
    """All scored cells, later shards overriding earlier ones for the same cell."""
    cells = {}
    for f in sorted(RES.glob(SHARDS), key=lambda f: f.stat().st_mtime):
        try:
            data = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError) as e:
            print("skipping %s: %s" % (f.name, type(e).__name__))
            continue
        for r in data:
            key = (r.get("run"), r.get("ckpt"), r.get("nfe_per_sample"),
                   float(r.get("alpha", 1.0)), r.get("nfe_budget"))
            cells[key] = r
    return list(cells.values())


def expand_fixn(r):
    """Rename the fixed-n keys to fix<n>_<name> so cells scored at different n can be mixed."""
    n = int(r.get("fixn_n", 0) or 0)
    if n and "fix%d_vendi" % n not in r:
        for k in [k for k in r if k.startswith("fixn_")
                  and k not in ("fixn_n", "fixn_sizes", "fixn_target")]:
            r["fix%d_%s" % (n, k.split("_", 1)[1])] = r[k]
        r["fixn_sizes"] = sorted(set(r.get("fixn_sizes") or []) | {n})


def annotate(r):
    run = r["run"]
    alpha = float(r.get("alpha", 1.0))
    if run == "teacher":
        return dict(r, arm="Teacher", seed=-1, it=-1, alpha=alpha, is_last=False)
    arm = next((name for name, prefix in ARMS if run.startswith(prefix)), None)
    if arm is None or "_s" not in run:
        return None
    actflow = arm.startswith("ActFlow")
    if actflow and r.get("nfe_per_sample") == 100:
        arm += " (100 NFE)"
    ck = r.get("ckpt", "-")
    if ck == "pretrained.pt":
        it = 0
    elif ck == "ckpt_0.pt":
        it = 0 if actflow else None
    elif ck.startswith("ckpt_"):
        it = int(ck[5:].split(".")[0])
    elif ck == "last.pt":
        it = num_iters(run)
    else:
        it = None
    if it is None or it < 0:
        return None
    return dict(r, arm=arm, seed=int(run.rsplit("_s", 1)[1]), it=it, alpha=alpha,
                is_last=(it == num_iters(run)))


def qm9_rows(budget=NFE_BUDGET, verbose=False):
    rows = []
    for r in read_cells():
        if r.get("nfe_budget") != budget:
            continue
        a = annotate(r)
        if a is None:
            continue
        expand_fixn(a)
        rows.append(a)
    total = len(rows)

    cell = lambda r: (r["run"], r["it"], r["alpha"], r.get("nfe_per_sample"))
    numbered = {cell(r) for r in rows if r.get("ckpt") != "last.pt"}
    rows = [r for r in rows if not (r.get("ckpt") == "last.pt" and cell(r) in numbered)]
    if verbose:
        print("kept %d of %d scored cells at budget %d" % (len(rows), total, budget))
    return rows


def matched(rows, nfe=MATCH_NFE):
    return [r for r in rows if r["alpha"] == 1.0 and r["arm"] != "Teacher"
            and (r.get("nfe_per_sample") == nfe or r["arm"] == "ActFlow (100 NFE)")]


def teacher_rows(rows, nfe):
    return [r for r in rows if r["arm"] == "Teacher" and r["alpha"] == 1.0
            and r.get("nfe_per_sample") == nfe]


def vals(rows, key, scale=1.0):
    return [scale * r[key] for r in rows if r.get(key) is not None]


def keys_for(names):
    return [(k,) + KEYS[k] for k in names]


def resolve_keys(rows, arms, names):
    """Fixed-n metrics are read at the largest n that every cell reports."""
    sub = [r for r in rows if r["arm"] in arms]
    sizes = sorted({n for r in sub for n in (r.get("fixn_sizes") or [])}, reverse=True)
    out = []
    for key, ylab, scale, title in keys_for(names):
        if key != "fixn_vendi":
            out.append((key, ylab, scale, title))
            continue
        full = next((n for n in sizes if all("fix%d_vendi" % n in r for r in sub)), None)
        part = full or next((n for n in sizes if any("fix%d_vendi" % n in r for r in sub)), None)
        if part is None:
            print("no cell reports vendi at any sample size, panel empty")
            out.append(("fix0_vendi", ylab % 0, scale, title))
            continue
        if full is None:
            short = sum(1 for r in sub if "fix%d_vendi" % part not in r)
            print("%d of %d cells produced fewer than %d valid molecules and have no Vendi point"
                  % (short, len(sub), part))
        print("fixed-n panels at n = %d" % part)
        out.append(("fix%d_vendi" % part, ylab % part, scale, title))
    return out


def common_iter(rows, arms, it):
    per = [{r["it"] for r in rows if r["arm"] == a and r["it"] >= 0} for a in arms]
    per = [s for s in per if s]
    if not per:
        return None
    shared = set.intersection(*per)
    if not shared:
        print("no iteration is scored for every arm: %s"
              % {a: sorted(s) for a, s in zip(arms, per)})
        return None
    if it in shared:
        return it
    below = [x for x in shared if x <= it]
    pick = max(below) if below else max(shared)
    print("iteration %s not scored for every arm, using %d (shared: %s)"
          % (it, pick, sorted(shared)))
    return pick


def few_step(rows, it=IT, nfes=LOW_NFE):
    at = [r for r in rows if r.get("nfe_per_sample") in nfes and r["alpha"] == 1.0]
    arms = [a for a in BUDGET_ARMS if any(r["arm"] == a for r in at)]
    it = common_iter(at, arms, it)
    if it is None:
        return [], [], None
    sub = [r for r in at if r["arm"] == "Teacher" or (r["arm"] in arms and r["it"] == it)]
    shown = arms + (["Teacher"] if any(r["arm"] == "Teacher" for r in sub) else [])
    return sub, shown, it


# ------------------------------------------------------------------- drawing

def common_seed_rows(sub, xkey):
    xs = sorted({r[xkey] for r in sub})
    if not xs:
        return []
    seeds = set.intersection(*({r["seed"] for r in sub if r[xkey] == x} for x in xs))
    return [r for r in sub if r["seed"] in seeds]


def metric_panels(ax, rows, arms, xkey, xlabel, keys, xticks=None, common=False):
    """One panel per metric, one curve per arm, mean and sd over seeds at each x."""
    for j, (key, ylab, scale, title) in enumerate(keys):
        for arm in arms:
            sub = [r for r in rows if r["arm"] == arm]
            if common:
                sub = common_seed_rows(sub, xkey)
            xs = sorted({r[xkey] for r in sub})
            series(ax[j], arm, xs,
                   [vals([r for r in sub if r[xkey] == x], key, scale) for x in xs])
        if key in LOG_KEYS:
            ax[j].set_yscale("log")
        frame(ax[j], chr(97 + j), title, xlabel, ylab, xticks)


def reference_line(ax, teacher, key, scale):
    v = vals(teacher, key, scale)
    if v:
        ax.axhline(float(np.mean(v)), color=C_ABL_NP, ls="--", lw=1.0, zorder=1)


def reference_lines(ax, teacher, keys):
    for j, (key, _, scale, _) in enumerate(keys):
        reference_line(ax[j], teacher, key, scale)


def teacher_handle(label):
    return Line2D([], [], color=C_ABL_NP, ls="--", lw=1.0, label=label)


# ------------------------------------------------------------- main figure

PANEL_ARMS = ("Expanse", "Rec-F", "ActFlow", "ActFlow (100 NFE)")
PANEL_NAMES = {"Expanse": "Expanse, 4 steps", "Rec-F": "Rec-F, 4 steps",
               "ActFlow": "ActFlow, 4 steps", "ActFlow (100 NFE)": "ActFlow, 100 steps"}
PANEL_KEYS = ("new_total", "cov0.2", "sample_val", "outside")
STAGES = (("Start", lambda r: r["it"] == 0),
          ("Iter. 100", lambda r: r["it"] == 100),
          ("Last", lambda r: r["is_last"]))
STAGE_BARS = (("new_total", "New by stage", "g"), ("sample_val", "Validity by stage", "h"))
STEPS = {"ActFlow": "4 steps", "ActFlow (100 NFE)": "100 steps", "Expanse": "4 steps"}


def panel_figure(out=None):
    out = out or FIG / "panel_qm9.png"
    rows = qm9_rows()
    sel = matched(rows)
    arms = [a for a in PANEL_ARMS if any(r["arm"] == a for r in sel)]
    if not arms:
        print("no QM9 rows")
        return
    teacher = teacher_rows(rows, MATCH_NFE)
    keys = keys_for(PANEL_KEYS)
    h = handles(arms, [PANEL_NAMES[a] for a in arms])
    if teacher:
        h.append(teacher_handle("Teacher, 4 steps"))
    fig, ax = grid(2, 4, rows_needed(len(h), 3))

    metric_panels(ax[0], sel, arms, "it", "Iteration", keys, (0, 100, 200))
    reference_lines(ax[0], teacher, keys)

    if SPACE_CACHE.exists():
        E_ref, sp_arms, E_arms, _, _, _, counts = load_space(False)
        sp = {n: (E, c) for n, E, c in zip(sp_arms, E_arms, counts)}
    else:
        E_ref, sp = None, {}
        print("no space cache, fingerprint panels empty")
    for col, (title, members, letter) in enumerate(
            (("ActFlow", ("ActFlow (100 NFE)", "ActFlow"), "e"),
             ("Expanse", ("Expanse",), "f"))):
        a = ax[1, col]
        panel_title(a, letter, title)
        a.set_xticks([])
        a.set_yticks([])
        if E_ref is None:
            continue
        a.scatter(E_ref[:, 0], E_ref[:, 1], s=4, c="#C3C3C3", linewidths=0, zorder=1)
        parts = []
        for z, member in enumerate(members):
            if member not in sp:
                continue
            E, c = sp[member]
            a.scatter(E[:, 0], E[:, 1], s=1.5 if c > 1000 else 4.0,
                      c=STYLE[member]["color"], alpha=0.75, linewidths=0, zorder=2 + z)
            parts.append("%s %d" % (STEPS[member], c))
        a.set_xlabel("Valid: " + ", ".join(parts), fontsize=7, labelpad=2)

    stages = [s for s in STAGES
              if all(any(r["arm"] == a and s[1](r) for r in sel) for a in arms)]
    w = 0.8 / len(arms)
    for col, (key, title, letter) in zip((2, 3), STAGE_BARS):
        ylab, scale, _ = KEYS[key]
        a = ax[1, col]
        for k, arm in enumerate(arms):
            for si, (_, pick) in enumerate(stages):
                sub = [r for r in sel if r["arm"] == arm and pick(r)]
                bar(a, si + (k - (len(arms) - 1) / 2) * w, vals(sub, key, scale), w,
                    STYLE[arm]["color"])
        reference_line(a, teacher, key, scale)
        frame(a, letter, title, "", ylab, range(len(stages)), axis="y")
        a.set_xticklabels([s for s, _ in stages])
    finish(fig, out, h, 3)


# --------------------------------------------------------- factorial figure

FACTORIAL_ARMS = ("Rec-F", "Rec-F + mixture", "No mixture", "Endpoint", "Expanse")
FACTORIAL_SEEDS = (0, 1, 2)


def qm9_log_counts(run):
    for p in (QM9 / run / "log.txt", ROOT / "logs" / ("%s.log" % run)):
        if not p.exists():
            continue
        text = p.read_text()
        pos = re.findall(r"n_pos: (\d+)", text)
        acc = re.findall(r"n_accepted: (\d+)", text)
        if pos:
            return int(pos[-1]), (int(acc[-1]) if acc else np.nan)
    return np.nan, np.nan


def factorial_figure(out=None):
    """Every part of the method knocked out once on QM9 at 4 steps: Rec-F queries the model's
    own samples, Rec-F + mixture adds the rejections, No mixture drops them from the method,
    Endpoint queries the end of the probe path instead of the selected point."""
    out = out or FIG / "panel_qm9_factorial.png"
    rows = [r for r in matched(qm9_rows())
            if r["arm"] in FACTORIAL_ARMS and r["seed"] in FACTORIAL_SEEDS]
    arms = [a for a in FACTORIAL_ARMS if any(r["arm"] == a for r in rows)]
    if not arms:
        print("no QM9 factorial rows")
        return
    h = handles(arms)
    fig, ax = grid(1, 4, rows_needed(len(h), 4))
    metric_panels(ax, rows, arms, "it", "Iteration", keys_for(("new_total", "sample_val")),
                  ITER_TICKS)

    last = {a: [r for r in rows if r["arm"] == a and r["is_last"]] for a in arms}
    counts = {a: [qm9_log_counts(r["run"]) for r in last[a]] for a in arms}
    for k, (key, title, ylab, letter) in enumerate(
            (("fix100_new_total", "Per 100 valid", "New clusters", "c"),
             (None, "Distinct positives", "Positives (last round)", "d"))):
        a = ax[2 + k]
        for i, arm in enumerate(arms):
            v = ([c[0] for c in counts[arm]] if key is None else vals(last[arm], key))
            bar(a, i, v, 0.7, STYLE[arm]["color"])
        frame(a, letter, title, "", ylab, [], axis="y")
        if key is None:
            v = [c[0] for arm in arms for c in counts[arm] if np.isfinite(c[0])]
            if v:
                a.set_ylim(0.95 * min(v), 1.02 * max(v))

    print("%-16s %4s %16s %16s %16s %16s %16s %16s %16s"
          % ("arm", "n", "new_total", "per100", "valid", "distinct_pos", "accepted",
             "probe_valid", "travel"))
    ref = last.get("Rec-F", [])
    for arm in arms:
        L = last[arm]
        runs = sorted({r["run"] for r in L})
        print("%-16s %4d %16s %16s %16s %16s %16s %16s %16s"
              % (arm, len(L), fmt(vals(L, "new_total")), fmt(vals(L, "fix100_new_total")),
                 fmt(vals(L, "sample_val", 100.0)), fmt([c[0] for c in counts[arm]]),
                 fmt([c[1] for c in counts[arm]]),
                 fmt([100 * log_mean(QM9 / r, "probe_valid") for r in runs]),
                 fmt([log_mean(QM9 / r, "travel") for r in runs])), flush=True)
        if arm != "Rec-F" and ref:
            for key in ("new_total", "fix100_new_total", "sample_val"):
                log_welch("%s - Rec-F %s" % (arm, key), vals(L, key), vals(ref, key))
    finish(fig, out, h, 4)


# ------------------------------------------------- realized rejection rate

LOG_RATE = re.compile(r"\(iter=(\d+)\).*?n_neg: (\d+).*?dgamma: ([0-9.]+)")
REJECTION_COLORS = ("#D7352A", "#8A3FFC", "#2A7FD7", "#2E8B57")


def rejection_figure(out=None, window=20):
    out = out or FIG / "qm9_rejection.png"
    data, args = {}, {}
    for d in sorted(QM9.glob("qm9_s*")):
        log = d / "log.txt"
        if not log.exists():
            continue
        rec = []
        for line in log.read_text().splitlines():
            m = LOG_RATE.search(line)
            if m:
                rec.append((int(m.group(1)), int(m.group(2)), float(m.group(3))))
        if rec:
            data[d.name] = np.array(rec)
            args[d.name] = yaml.safe_load((d / "args.yaml").read_text())
    if not data:
        print("no qm9_s* log with dgamma")
        return

    pooled_n, pooled_zero = 0, 0
    for name, a in data.items():
        has = a[:, 1] > 0
        zero = has & (a[:, 2] == 0.0)
        pooled_n += int(has.sum())
        pooled_zero += int(zero.sum())
        n_gen = int(args[name]["n_gen"])
        gmax = float(args[name]["gamma_max"])
        base = min(1.0, 0.5 / (n_gen + 0.5) / gmax)
        print("%-16s rounds %3d, rounds with rejections %3d, zero realized rate %3d (%.3f), "
              "rounding alone predicts %.3f"
              % (name, len(a), int(has.sum()), int(zero.sum()),
                 zero.sum() / max(has.sum(), 1), base))
    print("pooled: %d of %d rounds with rejections have zero realized rate (%.3f)"
          % (pooled_zero, pooled_n, pooled_zero / max(pooled_n, 1)))

    edges = np.arange(0, max(a[:, 0].max() for a in data.values()) + window, window)
    first = next(iter(args.values()))
    fig, ax = grid(1, 3)
    for c, (name, a) in zip(REJECTION_COLORS, data.items()):
        ax[0].plot(a[:, 0], a[:, 1], color=c, lw=LW, label=name)
        xs, frac, mean = [], [], []
        for lo in edges[:-1]:
            b = a[(a[:, 0] >= lo) & (a[:, 0] < lo + window) & (a[:, 1] > 0)]
            if len(b) == 0:
                continue
            xs.append(lo + window / 2)
            frac.append(float(np.mean(b[:, 2] == 0.0)))
            mean.append(float(np.mean(b[:, 2])))
        ax[1].plot(xs, frac, color=c, lw=LW, marker="o", ms=3)
        ax[2].plot(xs, mean, color=c, lw=LW, marker="o", ms=3)
    ax[2].axhline(float(first["gamma_max"]) / 2, color=C_ABL_NP, ls="--", lw=1.0)
    frame(ax[0], "a", "Buffer", "Iteration", "Rejections stored", ITER_TICKS)
    frame(ax[1], "b", "Zero realized rate", "Iteration", "Zero-rate rounds", ITER_TICKS)
    frame(ax[2], "c", "Mean realized rate", "Iteration", r"Realized rate $\widehat\gamma$",
          ITER_TICKS)
    inset_legend(ax[0], None, "upper left")
    finish(fig, out)


# ------------------------------------------------- metrics over training, NFE

def iterations_figure(out=None, nfe=MATCH_NFE):
    out = out or FIG / ("qm9_iters_nfe%d_b%d.png" % (nfe, NFE_BUDGET))
    rows = qm9_rows()
    sub = matched(rows, nfe)
    arms = [a for a in ITER_ARMS if any(r["arm"] == a for r in sub)]
    if not arms:
        print("warning: no rows at %d NFE, budget %d" % (nfe, NFE_BUDGET))
        return
    keys = resolve_keys(sub, arms, ALL_KEYS)
    teacher = teacher_rows(rows, nfe)
    h = handles(arms) + ([teacher_handle("Teacher (%d NFE)" % nfe)] if teacher else [])
    fig, ax = grid(2, 4, rows_needed(len(h), 4),
                   "%d NFE per sample, %d NFE per cell" % (nfe, NFE_BUDGET))
    ax = ax.ravel()
    metric_panels(ax, sub, arms, "it", "Iteration", keys, ITER_TICKS, common=True)
    reference_lines(ax, teacher, keys)
    finish(fig, out, h, 4)


def budget_figure(out=None, it=IT):
    rows = qm9_rows()
    sub, shown, it = few_step(rows, it)
    if not shown:
        print("warning: no few-step rows at budget %d" % NFE_BUDGET)
        return
    out = out or FIG / ("qm9_budget_b%d_it%d.png" % (NFE_BUDGET, it))
    keys = resolve_keys(sub, shown, ALL_KEYS)
    teacher = teacher_rows(rows, TEACHER_NFE)
    h = handles(shown) + ([teacher_handle("Teacher (%d NFE)" % TEACHER_NFE)] if teacher else [])
    fig, ax = grid(2, 4, rows_needed(len(h), 4),
                   "Matched budget: %d NFE per cell, iteration %d" % (NFE_BUDGET, it))
    ax = ax.ravel()
    metric_panels(ax, sub, shown, "nfe_per_sample", "NFE per sample", keys, LOW_NFE,
                  common=True)
    reference_lines(ax, teacher, keys)
    finish(fig, out, h, 4)


def cost_figure(out=None, it=IT):
    rows = qm9_rows()
    sub, shown, it = few_step(rows, it)
    if not shown:
        print("warning: no few-step rows at budget %d" % NFE_BUDGET)
        return
    out = out or FIG / ("qm9_cost_b%d_it%d.png" % (NFE_BUDGET, it))
    fig, ax = grid(1, 2)
    for arm in shown:
        fs = sorted({r["nfe_per_sample"] for r in sub if r["arm"] == arm})
        cells = [[r for r in sub if r["arm"] == arm and r["nfe_per_sample"] == f] for f in fs]
        cost = [mean_sd(vals(c, "nfe_per_valid")) for c in cells]
        val = [mean_sd(vals(c, "sample_val", 100.0)) for c in cells]
        cov = [mean_sd(vals(c, "cov0.2")) for c in cells]
        print("%-22s %s" % (arm, ", ".join(
            "%d NFE: val %.0f%%, cov %.0f, %.1f NFE/valid"
            % (fs[i], val[i][0], cov[i][0], cost[i][0]) for i in range(len(fs)))))
        for j, ys in ((0, val), (1, cov)):
            ax[j].errorbar([c[0] for c in cost], [y[0] for y in ys],
                           xerr=[c[1] for c in cost], yerr=[y[1] for y in ys],
                           lw=LW, capsize=CAP, zorder=3, **STYLE[arm])
    frame(ax[0], "a", "Validity vs. cost", "NFE per valid molecule", "Validity (%)")
    frame(ax[1], "b", "Coverage vs. cost", "NFE per valid molecule", r"Clusters ($\tau$=0.2)")
    for a in ax:
        a.set_xscale("log")
    inset_legend(ax[0], handles(shown), "center right")
    finish(fig, out)


def scaling_figure(out=None, it=IT, tau=0.2):
    rows = qm9_rows()
    sub, shown, it = few_step(rows, it)
    arms = [a for a in shown if a != "Teacher"]
    if not arms:
        print("warning: no few-step rows for the scaling figure")
        return
    out = out or FIG / ("qm9_scaling_b%d_it%d.png" % (NFE_BUDGET, it))
    ek, pk = "exp%g" % tau, "pref%g" % tau
    fig, ax = grid(1, 2)
    for arm in arms:
        fs = sorted({r["nfe_per_sample"] for r in sub if r["arm"] == arm})
        cells = [[r for r in sub if r["arm"] == arm and r["nfe_per_sample"] == f] for f in fs]
        for j, k in ((0, ek), (1, pk)):
            series(ax[j], arm, fs, [vals(c, k) for c in cells])
        print("%-22s exponent %s" % (arm, ["%.3f" % mean_sd(vals(c, ek))[0] for c in cells]))
    frame(ax[0], "a", "Growth rate", "NFE per sample", "Coverage exponent in NFE", LOW_NFE)
    frame(ax[1], "b", "Offset", "NFE per sample", "Coverage prefactor", LOW_NFE)
    ax[1].set_yscale("log")
    inset_legend(ax[0], handles(arms), "upper right")
    finish(fig, out)


# ---------------------------------------------- fingerprint space diagnostic

def _pack(fps):
    from rdkit import DataStructs
    return np.array([[int(c) for c in DataStructs.BitVectToText(f)] for f in fps],
                    dtype=np.uint8)


def space_checkpoint(run, it=IT):
    d = QM9 / run / "checkpoints"
    ck = d / ("ckpt_%d.pt" % it)
    return ck if ck.exists() else d / "last.pt"


def collect_fps(dom, run, ck, nfe, n_draw, batch, dev):
    from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect
    from diffusiongym import construct_env
    from diffusiongym.rewards import DummyReward
    from diffusiongym.molecules import QM9BaseModel
    from expanse.core_qm9 import QM9DriftGenerator
    from expanse.evaluate_qm9 import sample_nfe

    blob = torch.load(ck, map_location=dev, weights_only=False)
    env, gen = None, None
    if "vf" in blob:
        gen = QM9DriftGenerator(dom.base)
        gen.vf.load_state_dict(blob["vf"])
        gen.film.load_state_dict(blob["film"])
    else:
        m = QM9BaseModel(device=dev)
        m.model.eval()
        m.load_state_dict(blob)
        env = construct_env(m, DummyReward(), nfe)

    fps, drawn = [], 0
    while drawn < n_draw:
        b = min(batch, n_draw - drawn)
        if env is not None:
            with torch.no_grad():
                g = env.sample(b, pbar=False).latent
        else:
            g = sample_nfe(dom.base, gen, b, nfe, 1.0, dev)
        _, ok = dom.valid_mols(g)
        fps += [GetMorganFingerprintAsBitVect(mol, 2, nBits=2048) for mol in ok]
        drawn += b
    stats = dom.reference_metrics(fps, []) if fps else {}
    print("  %-22s %s: %d valid from %d draws at %d NFE, ref_frac %.3f, "
          "new_total %.0f, outside %.3f"
          % (run, ck.name, len(fps), drawn, nfe, stats.get("ref_frac", 0.0),
             stats.get("new_total", 0.0), stats.get("outside", 0.0)), flush=True)
    return fps, stats


def build_space(budget=NFE_BUDGET, batch=64, nfe=MATCH_NFE, it=IT, ref_pool=None,
                ref_cache=None, ref_radius=0.8, seed=0, cap=4000):
    from expanse.core_qm9 import QM9Domain

    ref_pool = ref_pool or str(QM9 / "assets" / "qm9_pool_200k.pt")
    ref_cache = ref_cache or str(QM9 / "assets" / "ref_r0.8.pkl")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dom = QM9Domain(dev)
    n_ref = dom.build_reference(ref_pool, n=20000, radius=ref_radius, cache=ref_cache)
    print("reference packing: %d centers at radius %.2f" % (n_ref, ref_radius), flush=True)

    ref = _pack(dom.ref_fps)
    rng = np.random.default_rng(seed)
    arms, packs, counts = [], [], []
    for arm, (run, arm_nfe) in SPACE_RUNS.items():
        ck = space_checkpoint(run, it)
        if not ck.exists():
            print("  skipping %s: no checkpoint in %s" % (arm, run))
            continue
        n_draw = max(1, budget // max(1, arm_nfe))
        fps, _ = collect_fps(dom, run, ck, arm_nfe, n_draw, batch, dev)
        if not fps:
            continue
        counts.append(len(fps))
        if len(fps) > cap:
            idx = np.sort(rng.choice(len(fps), cap, replace=False))
            fps = [fps[int(i)] for i in idx]
        arms.append(arm)
        packs.append(_pack(fps))
    if not arms:
        raise RuntimeError("no arm produced fingerprints")

    X = np.concatenate([ref] + packs, 0)
    bounds = np.cumsum([len(ref)] + [len(p) for p in packs])
    try:
        import umap
        red = umap.UMAP(n_components=2, metric="jaccard", n_neighbors=15, min_dist=0.1,
                        random_state=seed)
        E = red.fit_transform(X)
        method = "umap-joint"
    except Exception as e:
        print("  umap unavailable (%s), falling back to MDS" % type(e).__name__)
        from sklearn.metrics import pairwise_distances
        D = pairwise_distances(X, metric="jaccard") ** 2
        J = np.eye(len(X)) - 1.0 / len(X)
        B = -0.5 * J @ D @ J
        w, V = np.linalg.eigh(B)
        idx = np.argsort(w)[::-1][:2]
        E = V[:, idx] * np.sqrt(np.clip(w[idx], 1e-9, None))
        method = "mds-joint"

    E_ref = E[:bounds[0]]
    E_arms = [E[bounds[i]:bounds[i + 1]] for i in range(len(arms))]

    RES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SPACE_CACHE, ref=E_ref, arms=np.array(arms, dtype=object),
                        method=np.array(method), nfe=np.array(nfe), budget=np.array(budget),
                        counts=np.array(counts, dtype=np.int64),
                        **{"arm%d" % i: e for i, e in enumerate(E_arms)})
    print("wrote %s (%s)" % (SPACE_CACHE, method))
    return E_ref, arms, E_arms, method, nfe, budget, counts


def load_space(rebuild=False, **kw):
    if rebuild or not SPACE_CACHE.exists():
        return build_space(**kw)
    z = np.load(SPACE_CACHE, allow_pickle=True)
    arms = list(z["arms"])
    return (z["ref"], arms, [z["arm%d" % i] for i in range(len(arms))], str(z["method"]),
            int(z["nfe"]), int(z["budget"]), list(z["counts"]))


def space_frame(ax, E_ref, lo, hi, letter, name, count):
    ax.scatter(E_ref[:, 0], E_ref[:, 1], s=4, c="#C3C3C3", linewidths=0, zorder=1)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("%d valid" % count, fontsize=7, labelpad=2)
    panel_title(ax, letter, name)


def space_figure(out=None, rebuild=False, res=200, bw=0.005, decades=1.5, nlev=4,
                 alphas=(0.2, 0.4), **kw):
    from scipy.ndimage import gaussian_filter
    out = out or FIG / "qm9_space.png"
    E_ref, arms, E_arms, method, nfe, budget, counts = load_space(rebuild, **kw)

    pts = np.concatenate([E_ref] + E_arms, 0)
    lo, hi = pts.min(0), pts.max(0)
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad

    xe = np.linspace(lo[0], hi[0], res + 1)
    ye = np.linspace(lo[1], hi[1], res + 1)
    gx, gy = np.meshgrid(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]))
    sigma = bw * res
    dens = []
    for E, m in zip(E_arms, counts):
        hist = np.histogram2d(E[:, 0], E[:, 1], bins=[xe, ye])[0].T
        dens.append(gaussian_filter(hist * (m / len(E)), sigma, mode="constant"))
    vmax = max(d.max() for d in dens)
    lv = np.geomspace(vmax * 10.0 ** -decades, vmax, nlev + 1)
    lv[-1] *= 1 + 1e-9

    n = len(arms)
    fig, ax = grid(2, n)
    for k, (arm, E, d) in enumerate(zip(arms, E_arms, dens)):
        c = STYLE[arm]["color"]
        space_frame(ax[0, k], E_ref, lo, hi, chr(97 + k), arm, counts[k])
        ax[0, k].scatter(E[:, 0], E[:, 1], s=1.5, c=c, alpha=0.6, linewidths=0, zorder=2)
        cols = [to_rgba(c, a) for a in np.linspace(alphas[0], alphas[1], nlev)]
        space_frame(ax[1, k], E_ref, lo, hi, chr(97 + n + k), arm, counts[k])
        ax[1, k].contourf(gx, gy, d, levels=lv, colors=cols, zorder=2)
    finish(fig, out)


# ------------------------------------------------------------ audit and table

def audit(budget=NFE_BUDGET):
    rows = qm9_rows(budget, verbose=True)
    cell = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in rows:
        cell[(r.get("nfe_per_sample"), r["alpha"])][r["it"]].add("%s(s%d)" % (r["arm"], r["seed"]))
    print("\nbudget %s NFE per cell" % budget)
    for k in sorted(cell, key=lambda x: (x[0] or 0, x[1])):
        for i in sorted(cell[k]):
            print("nfe=%-4s alpha=%-5s it=%-5s : %s" % (k[0], k[1], i, " ".join(sorted(cell[k][i]))))

    sizes = sorted({n for r in rows for n in (r.get("fixn_sizes") or [])})
    top = max(sizes, default=0)
    short = [r for r in rows if r.get("fixn_n", 0) < top]
    print("\nfixed-n ladder %s: %d of %d cells did not reach %d"
          % (sizes, len(short), len(rows), top))
    for r in sorted(short, key=lambda r: (r["arm"], r.get("nfe_per_sample", 0), r["it"])):
        print("  %-22s nfe=%-3s it=%-5s alpha=%-5s largest n=%-5s (%d valid of %d draws)"
              % (r["arm"], r.get("nfe_per_sample"), r["it"], r["alpha"], r.get("fixn_n", 0),
                 r.get("n_valid", 0), r.get("n_draw", 0)))

    print("\nseeds per arm and NFE at alpha=1")
    per = collections.defaultdict(set)
    for r in rows:
        if r["alpha"] == 1.0:
            per[(r["arm"], r.get("nfe_per_sample"))].add((r["seed"], r["it"]))
    for (arm, f) in sorted(per, key=lambda x: (str(x[0]), x[1] or 0)):
        s = sorted({x[0] for x in per[(arm, f)]})
        its = sorted({x[1] for x in per[(arm, f)]})
        print("%-22s nfe=%-4s seeds=%-10s iters=%s" % (arm, f, s, its))


def table(budget=NFE_BUDGET, it=IT, nfes=(1, 4, 100)):
    rows = qm9_rows(budget, verbose=True)
    shown = [a for a in TABLE_ARMS if any(r["arm"] == a for r in rows)]
    it = common_iter(rows, shown, it)
    if it is None:
        print("no shared iteration, table skipped")
        return
    keys = resolve_keys(rows, shown, CORE_KEYS)
    print("\niteration %d, alpha=1, budget %d NFE per cell" % (it, budget))
    print("%-22s %4s %7s %5s %-9s " % ("arm", "nfe", "draws", "n", "seeds")
          + " ".join("%16s" % k for k, _, _, _ in keys))
    for arm in shown + ["Teacher"]:
        sub = [r for r in rows if r["arm"] == arm and r["alpha"] == 1.0
               and r.get("nfe_per_sample") in nfes and (arm == "Teacher" or r["it"] == it)]
        for f in sorted({r["nfe_per_sample"] for r in sub}):
            s = [r for r in sub if r["nfe_per_sample"] == f]
            cells = []
            for k, _, scale, _ in keys:
                v = vals(s, k, scale)
                cells.append(("%8.2f+-%6.2f" % mean_sd(v)) if v else "%16s" % "-")
            seeds = ",".join(str(x) for x in sorted({r["seed"] for r in s}))
            print("%-22s %4d %7d %5d %-9s " % (arm, f, s[0].get("n_draw", 0), len(s), seeds)
                  + " ".join(cells))


# ----------------------------------------------------------------- step sweep

STEP_PARADIGMS = (("drift", "Drift"), ("prime", "Priming"), ("flow", "Flow"))
STEP_RUN = re.compile(r"(drift|prime|flow|qm9n)(_rec)?(?:_n(\d))?_s(\d+)$")
STEP_LATE = ("ckpt_100.pt", "ckpt_150.pt", "last.pt")
STEP_KS = (1, 2, 3, 4)
STEP_KEYS = ("new_total", "cov0.2", "cov0.3", "sample_val")


def step_cells(cells):
    """Scored cells of the step runs keyed by (paradigm, arm, training steps, seed) and then by
    (checkpoint, scoring steps). The 4-step drift runs are qm9n, and the 4-step Priming and flow
    runs carry no step token."""
    out = collections.defaultdict(dict)
    for r in cells:
        if r.get("nfe_budget") != NFE_BUDGET or float(r.get("alpha", 1.0)) != 1.0:
            continue
        m = STEP_RUN.match(r["run"])
        if m is None:
            continue
        par, rec, k, seed = m.groups()
        par = "drift" if par == "qm9n" else par
        key = (par, "Rec-F" if rec else "Expanse", int(k) if k else 4, int(seed))
        out[key][(r["ckpt"], r["nfe_per_sample"])] = r
    return out


def actflow_last(cells):
    """ActFlow rows at the last checkpoint of each seed, grouped by scoring steps."""
    best = {}
    for r in cells:
        if r.get("nfe_budget") != NFE_BUDGET or not r["run"].startswith("af_w10_s"):
            continue
        ck = r["ckpt"]
        rank = 10 ** 6 if ck == "last.pt" else int(re.sub(r"\D", "", ck) or -1)
        k = (r["run"], r["nfe_per_sample"])
        if k not in best or rank > best[k][0]:
            best[k] = (rank, r)
    out = collections.defaultdict(list)
    for (_, nfe), (_, r) in best.items():
        out[nfe].append(r)
    return out

STEP_MIN_VALID = 100


def usable(rows, key):
    """Rows whose metric is meaningful. The outside fraction of a cell with fewer than
    STEP_MIN_VALID valid molecules is a ratio of a handful of molecules."""
    return [r for r in rows if key != "outside" or r.get("n_valid", 0) >= STEP_MIN_VALID]

def late_value(c, nfe, key):
    rows = usable([c[(ck, nfe)] for ck in STEP_LATE if (ck, nfe) in c], key)
    return float(np.mean([r[key] for r in rows])) if rows else None


def steps_figure(out=None):
    """Each paradigm trained and scored at k steps, one seed. The dashed line is the start
    generator at the same k, averaged over every run of the paradigm. ActFlow is its last
    checkpoint at k steps, and its 100-step value is the dotted line."""
    out = out or FIG / "qm9_steps.png"
    allc = read_cells()
    cells = step_cells(allc)
    af = actflow_last(allc)
    pars = [(p, n) for p, n in STEP_PARADIGMS if any(q[0] == p for q in cells)]
    if not pars:
        print("no step rows")
        return
    keys = keys_for(STEP_KEYS)
    h = handles(("Expanse", "Rec-F", "ActFlow"), ("Expanse", "Rec-F", "ActFlow, same steps"))
    h += [teacher_handle("Start generator"),
          Line2D([], [], color=STYLE["ActFlow (100 NFE)"]["color"], ls=":", lw=1.0,
                 label="ActFlow, 100 steps")]
    fig, ax = grid(len(keys), len(pars), rows_needed(len(h), 3))
    for col, (par, name) in enumerate(pars):
        mine = {q: c for q, c in cells.items() if q[0] == par}
        for row, (key, ylab, scale, title) in enumerate(keys):
            a = ax[row, col]
            xs, ys = [], []
            for k in STEP_KS:
                v = [c[("pretrained.pt", k)][key] for c in mine.values()
                     if ("pretrained.pt", k) in c]
                if v:
                    xs.append(k)
                    ys.append(scale * float(np.mean(v)))
            a.plot(xs, ys, color=C_ABL_NP, ls="--", lw=1.0, zorder=1)
            for arm in ("Rec-F", "Expanse"):
                xs, ys = [], []
                for k in STEP_KS:
                    v = [late_value(c, k, key) for q, c in mine.items()
                         if q[1] == arm and q[2] == k]
                    v = [x for x in v if x is not None]
                    if v:
                        xs.append(k)
                        ys.append(scale * float(np.mean(v)))
                a.errorbar(xs, ys, lw=LW, zorder=3, **STYLE[arm])
            xs = [k for k in STEP_KS if usable(af.get(k, []), key)]
            ms = [mean_sd(vals(usable(af[k], key), key, scale)) for k in xs]
            a.errorbar(xs, [m[0] for m in ms], yerr=[m[1] for m in ms], lw=LW, capsize=CAP,
                       zorder=2, **STYLE["ActFlow"])
            v = vals(af.get(100, []), key, scale)
            if v:
                a.axhline(float(np.mean(v)), color=STYLE["ActFlow (100 NFE)"]["color"],
                          ls=":", lw=1.0, zorder=1)
            frame(a, chr(97 + row * len(pars) + col), "%s, %s" % (name, title), "Steps",
                  ylab, STEP_KS)
    finish(fig, out, h, 3)


# ------------------------------------------------------------------- driver

FIGURES = (("panel", panel_figure), ("factorial", factorial_figure),
           ("rejection", rejection_figure), ("iters", iterations_figure),
           ("budget", budget_figure), ("cost", cost_figure), ("scaling", scaling_figure),
           ("steps", steps_figure))

def main():
    set_style()
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if not list(RES.glob(SHARDS)) and which not in ("space", "rejection"):
        print("no scored shards matching %s" % (RES / SHARDS))
        return
    if which in ("audit", "all"):
        audit()
    if which in ("table", "all"):
        for it in (0, IT, 200):
            table(it=it)
    for name, fn in FIGURES:
        if which in (name, "all"):
            fn()
    if which == "space":
        space_figure(rebuild="--rebuild" in sys.argv)


if __name__ == "__main__":
    main()
