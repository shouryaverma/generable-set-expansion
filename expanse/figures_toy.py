# drift/figures_toy.py
'''
Figures for the 2D benchmark. Every method is an Arm, a run family scored at a number of
sampling steps, so the one-step methods in drifting, Priming and flow, each paradigm's Rec-F, and
the released ActFlow sampled at 1 to 100 steps sit in the same panels wherever their runs exist.

CUDA_VISIBLE_DEVICES="" pixi run --frozen --no-install python -m expanse.figures_toy <name>
  toy          support pictures at gaps 1, 2, 4 and 6 for every method
  curves       coverage and validity over training at gaps 2 and 6, and the validity frontier
  results      every one-step method and its Rec-F against ActFlow at every gap, tau 0.05 and 0.01
  paradigms    each paradigm's method against its Rec-F and ActFlow at 1 and 100 steps
  steps        coverage against sampling steps, ActFlow at 1 to 100 steps against one-step methods
  ablations    what works where, the same arms for drifting, Priming and flow at gaps 2 and 6
  where        the ablations as one map of changes from the full method, with significance
  conversion   queries in the component against coverage, one dot per run
  frontier     travel, probe validity, hits and first hit against the gap, selection and endpoint
  threshold    density threshold at gap 2 and component coverage across gaps at small thresholds
  density      VSD and GenBO priors and the box sweep, against every paradigm
  genbo        GenBO with its regularizer, against every paradigm
  all
'''
import sys
from collections import namedtuple
from functools import lru_cache
from itertools import groupby

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

from expanse.evaluate import THRESHOLDS
from expanse.figures import (ACTFLOW_NFES, BOTTOM, C_ABL_NP, CKPTS, FIG, HSP, LEFT, LEGEND_ROW,
                             LETTERS, LW, NPTS, RIGHT, SIDE, STYLE, TAU, TOP, WSP, Arm,
                             alpha_sweep, bar, finish, frame, grid, group_stats, handles,
                             histogram, last_iter, log_mean, log_stats, mean_sd, metrics,
                             panel_title, point, pre_dirs, reference, rows_needed, run_dirs, runs,
                             series, set_style, sty, support_panel, welch, zorder_of)
import matplotlib.pyplot as plt  # after expanse.figures, which selects the Agg backend

GAPS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
SUB = (0.0, 1.0, 2.0, 4.0, 6.0)
HELD = (1.5, 2.5, 3.0, 5.0)
HELD_SHADE = "0.9"
GAP_TICKS = (0, 1, 2, 3, 4, 5, 6)
REGION_KEYS = (("cov", "Total", "Total coverage (%)"),
               ("island", "Component", "Component coverage (%)"),
               ("val", "Validity", "Validity (%)"))

# ------------------------------------------------------------------- arms

DRIFT = Arm("Expanse Drifting", "drift")
PRIMING = Arm("Expanse Priming", "priming")
FLOW1 = Arm("Expanse Flow", "flow1")
AF1 = Arm("ActFlow, 1 step", "af", "w100", nfe=1)
AF100 = Arm("ActFlow, 100 steps", "af", "w100")
AF13 = Arm("ActFlow (w=13)", "af", "w13")
REC = {
    "drift": Arm("Rec-F (drifting)", "drift", "rec"),
    "priming": Arm("Rec-F (Priming)", "priming", "rec"),
    "flow1": Arm("Rec-F (flow, 1 step)", "flow1", "rec"),
}

# Each one-step paradigm's method, its Rec-F, and ActFlow sampled in one step.
Paradigm = namedtuple("Paradigm", "key name method rec actflow")
PARADIGMS = (
    Paradigm("drift", DRIFT.label, DRIFT, REC["drift"], AF1),
    Paradigm("priming", PRIMING.label, PRIMING, REC["priming"], AF1),
    Paradigm("flow1", FLOW1.label, FLOW1, REC["flow1"], AF1),
)


def af_steps(nfe):
    """The released ActFlow (w=100) sampled with nfe steps. 100 is the steps it trained with."""
    return Arm("ActFlow (w=100)", "af", "w100", nfe=None if nfe == 100 else nfe)


# ----------------------------------------------------------------- helpers

def _tight_grid(nrows, ncols, legend_rows=0, side=SIDE, left=LEFT, right=RIGHT,
                wsp=WSP, hsp=HSP, top=TOP, bottom=BOTTOM):
    """Square side x side axes with custom spacing for panels without full axis labels."""
    width = left + right + ncols * side + (ncols - 1) * wsp
    leg = (LEGEND_ROW * legend_rows + 0.04) if legend_rows else 0.0
    height = top + nrows * side + (nrows - 1) * hsp + bottom + leg
    fig = plt.figure(figsize=(width, height))
    axes = np.empty((nrows, ncols), dtype=object)
    for r in range(nrows):
        for c in range(ncols):
            x0 = (left + c * (side + wsp)) / width
            y0 = (leg + bottom + (nrows - 1 - r) * (side + hsp)) / height
            axes[r, c] = fig.add_axes([x0, y0, side / width, side / height])
    return fig, (axes[0] if nrows == 1 else axes)


def unique(labels):
    return list(dict.fromkeys(labels))


def by_gap(arm, gaps, tau=TAU, n=NPTS, tag=None):
    """Group statistics for each gap that has finished runs."""
    out = {}
    for g in gaps:
        s = arm.stats(g, tau, n)
        if s is None:
            continue
        out[g] = s
        if tag:
            log_stats(tag, arm.label, "gap%.1f" % g, s)
    return out


def gap_series(ax, label, stats, key, dx=0.0, floor=False):
    xs = sorted(stats)
    series(ax, label, xs, [stats[g][key] for g in xs], dx, floor)


def curve(ax, x, Y, label):
    mu = np.nanmean(Y, 0)
    st = STYLE[label]
    z = zorder_of(label)
    ax.plot(x, mu, lw=LW, zorder=z, **st)
    if Y.shape[0] > 1:
        sd = np.nanstd(Y, 0, ddof=1)
        ax.fill_between(x, mu - sd, mu + sd, color=st["color"], alpha=0.16, lw=0, zorder=z - 0.5)


def over_ckpts(arm, gap, tau, n=NPTS):
    dirs = arm.dirs(gap)
    names = ["ckpt_%d.pt" % c for c in CKPTS] + ["last.pt"]
    cov, val, isl = [], [], []
    for d in dirs:
        rows = []
        for ck in names:
            if not (d / "checkpoints" / ck).exists():
                rows.append((np.nan, np.nan, np.nan))
                continue
            m = metrics(d, ck, tau, arm.alpha, n, gap=gap, nfe=arm.nfe, kind=arm.kind)
            rows.append((100 * m["cov"], 100 * m["sample_val"], 100 * m["island"]))
        r = np.array(rows)
        cov.append(r[:, 0])
        val.append(r[:, 1])
        isl.append(r[:, 2])
    its = CKPTS + [last_iter(dirs[-1])]
    return np.array(its), np.array(cov), np.array(val), np.array(isl)


def shade_held(ax):
    for g in HELD:
        ax.axvspan(g - 0.2, g + 0.2, color=HELD_SHADE, zorder=0, lw=0)


# --------------------------------------------------------- support pictures

TOY_GAPS = (1.0, 2.0, 4.0, 6.0)
TOY_ARMS = (None, DRIFT, REC["drift"], PRIMING, FLOW1, AF1, AF100)

def toy_figure(out=None, n=NPTS, tau=TAU):
    """Density support at tau of the first seed of every method. None is the pre-trained model."""
    out = out or FIG / "panel_toy.png"
    fig, ax = _tight_grid(len(TOY_GAPS), len(TOY_ARMS),
                          left=0.30, right=0.08, wsp=0.14, hsp=0.14, top=0.24, bottom=0.08)
    pre = pre_dirs("drift")
    for r, gap in enumerate(TOY_GAPS):
        for c, a in enumerate(TOY_ARMS):
            cell = ax[r, c]
            label = "Pre-trained" if a is None else a.label
            dirs = pre if a is None else a.dirs(gap)
            if r == 0:
                panel_title(cell, LETTERS[c], label)
            if not dirs:
                print("no runs for %s at gap %g" % (label, gap), flush=True)
                cell.axis("off")
                continue
            if a is None:
                H, _, g = histogram(dirs[0], "pretrained.pt", 1.0, n, gap)
            else:
                H, _, g = histogram(dirs[0], "last.pt", a.alpha, n, gap, a.nfe, a.kind)
            support_panel(cell, H, g, tau, STYLE[label]["color"])
            if c == 0:
                cell.set_ylabel(r"$\Delta$=%g" % gap)
    finish(fig, out)


# ----------------------------------------------------------- training curves

CURVE_GAPS = (2.0, 6.0)
CURVE_ARMS = (DRIFT, PRIMING, FLOW1, AF1, AF100, AF13, REC["drift"])
CURVE_COLS = (("Total", "Iteration", "Total coverage (%)"),
              ("Validity", "Iteration", "Validity (%)"),
              ("Component", "Iteration", "Component coverage (%)"),
              ("Total frontier", "Total coverage (%)", "Validity (%)"),
              ("Component frontier", "Component coverage (%)", "Validity (%)"))


def panel_curves(out=None, n=NPTS, tau=TAU):
    out = out or FIG / "panel_curves.png"
    h = handles(["Pre-trained"] + [a.label for a in CURVE_ARMS])
    fig, ax = _tight_grid(len(CURVE_GAPS), len(CURVE_COLS), rows_needed(len(h), 4),
                left=LEFT, right=0.34, wsp=0.58, hsp=0.42, top=0.24, bottom=0.40)
    pre = pre_dirs("drift")
    for r, gap in enumerate(CURVE_GAPS):
        a_cov, a_val, a_isl, a_tv, a_cv = ax[r]
        for a in CURVE_ARMS:
            if not a.dirs(gap):
                continue
            it, C, V, I = over_ckpts(a, gap, tau, n)
            curve(a_cov, it, C, a.label)
            curve(a_val, it, V, a.label)
            curve(a_isl, it, I, a.label)
            if a is DRIFT:
                f = alpha_sweep(a.dirs(gap), gap, tau, n)
                a_tv.plot(f["cov"], f["val"], lw=LW, zorder=zorder_of(a.label),
                          **sty(a.label, ms=3))
                a_cv.plot(f["island"], f["val"], lw=LW, zorder=zorder_of(a.label),
                          **sty(a.label, ms=3))
            else:
                s = a.stats(gap, tau, n)
                point(a_tv, a.label, s["cov"], s["val"])
                point(a_cv, a.label, s["island"], s["val"])
        if pre:
            m0 = metrics(pre[0], "pretrained.pt", tau, 1.0, n, gap=gap)
            for x, key in ((a_cov, "cov"), (a_val, "sample_val"), (a_isl, "island")):
                x.axhline(100 * m0[key], color=STYLE["Pre-trained"]["color"], ls="--", lw=1.0)
            point(a_tv, "Pre-trained", [100 * m0["cov"]], [100 * m0["sample_val"]])
            point(a_cv, "Pre-trained", [100 * m0["island"]], [100 * m0["sample_val"]])
        for j, (title, xlab, ylab) in enumerate(CURVE_COLS):
            frame(ax[r, j], LETTERS[r * len(CURVE_COLS) + j],
                  r"%s ($\Delta$=%g)" % (title, gap),
                  xlab if r == len(CURVE_GAPS) - 1 else "", ylab)
    finish(fig, out, h, 4)


# ----------------------------------------------------------------- results

RESULT_ARMS = (DRIFT, PRIMING, FLOW1, REC["drift"], REC["priming"], REC["flow1"],
               AF1, AF100, AF13)
RESULT_ROWS = (
    (TAU, (("cov", "Total", "Total coverage (%)"),
           ("island", "Component", "Component coverage (%)"),
           ("main", "Main", "Main coverage (%)"))),
    (0.01, (("cov", "Total", "Total coverage (%)"),
            ("island", "Component", "Component coverage (%)"),
            ("main", "Main", "Main coverage (%)"))),
    (None, (("val", "Validity", "Validity (%)"),
            ("hits", "Hits", "Queries in component"),
            ("first", "First hit", "Query index"))),
)


def panel_results(out=None, n=NPTS):
    """Every one-step method and its Rec-F against ActFlow at 1 and 100 steps, at every gap. Rows
    1 and 2 are coverage at tau 0.05, where it measures how mass is spread, and at tau 0.01, where
    it measures reach. Row 3 is validity, hits and first hit, which do not depend on tau."""
    out = out or FIG / "panel_results.png"
    h = handles([a.label for a in RESULT_ARMS]) + [Patch(color=HELD_SHADE, label="Held-out gap")]
    ncol = len(RESULT_ROWS[0][1])
    fig, ax = _tight_grid(len(RESULT_ROWS), ncol, rows_needed(len(h), 3),
                          left=LEFT, right=0.14, wsp=0.58, hsp=0.42, top=0.24, bottom=0.40)
    for r, (tau, keys) in enumerate(RESULT_ROWS):
        t = TAU if tau is None else tau
        for a in RESULT_ARMS:
            st = by_gap(a, GAPS, t, n, tag=None if tau is None else "results tau%g" % tau)
            for j, (key, _, _) in enumerate(keys):
                if key in ("first", "hits") and not a.trains():
                    continue
                gap_series(ax[r, j], a.label, st, key, floor=key in ("first", "hits"))
        for j, (key, title, ylab) in enumerate(keys):
            shade_held(ax[r, j])
            name = title if tau is None else r"%s ($\tau$=%g)" % (title, tau)
            xlab = r"Gap $\Delta$" if r == len(RESULT_ROWS) - 1 else ""
            frame(ax[r, j], LETTERS[r * ncol + j], name, xlab, ylab, GAP_TICKS)
            if key in ("first", "hits"):
                ax[r, j].set_yscale("log")
    finish(fig, out, h, 3)


# --------------------------------------------------------------- paradigms

PARADIGM_ROWS = (("cov", TAU, "Total coverage (%)"),
                 ("island", TAU, "Component coverage (%)"),
                 ("island", 0.01, r"Component, $\tau$=0.01 (%)"),
                 ("val", TAU, "Validity (%)"))


def panel_paradigms(out=None, n=NPTS):
    """One column per paradigm. Roles share a style across columns, so color reads as role."""
    out = out or FIG / "panel_paradigms.png"
    roles = ("Expanse", "Rec-F", "ActFlow, matched steps", "ActFlow, 100 steps")
    h = handles(roles, ("Expanse", "Rec-F", "ActFlow at the same steps", "ActFlow, 100 steps"))
    fig, ax = _tight_grid(len(PARADIGM_ROWS), len(PARADIGMS), rows_needed(len(h), 2),
                          left=LEFT, right=0.14, wsp=0.36, hsp=0.40, top=0.24, bottom=0.40)
    for c, p in enumerate(PARADIGMS):
        arms = [("Expanse", p.method), ("Rec-F", p.rec), ("ActFlow, matched steps", p.actflow)]
        if p.actflow is not AF100:
            arms.append(("ActFlow, 100 steps", AF100))
        st = {}
        for tau in sorted({t for _, t, _ in PARADIGM_ROWS}):
            for role, a in arms:
                tag = "paradigms tau%g" % tau if role in ("Expanse", "Rec-F") else None
                st[(role, tau)] = by_gap(a, SUB, tau, n, tag=tag)
        for r, (key, tau, ylab) in enumerate(PARADIGM_ROWS):
            for role, _ in arms:
                gap_series(ax[r, c], role, st[(role, tau)], key)
            xlab = r"Gap $\Delta$" if r == len(PARADIGM_ROWS) - 1 else ""
            frame(ax[r, c], LETTERS[r * len(PARADIGMS) + c], p.name, xlab,
                  ylab if c == 0 else "", SUB)
    finish(fig, out, h, 2)


# ------------------------------------------------------------ sampling steps

STEP_GAPS = (1.0, 2.0, 4.0, 6.0)
STEP_ONE = (DRIFT, PRIMING, FLOW1, REC["flow1"])
STEP_OFFSET = {"Expanse Drifting": 0.12, "Expanse Priming": 0.04, "Expanse Flow": -0.04,
               "Rec-F (flow, 1 step)": -0.12}


def panel_steps(out=None, n=NPTS):
    """Coverage against sampling steps. ActFlow is sampled at 1 to 100 steps from its 100-step
    checkpoints. Drifting, Priming and flow are one-step generators, shown with flow's Rec-F."""
    out = out or FIG / "panel_steps.png"
    h = handles(["ActFlow (w=100)"] + [a.label for a in STEP_ONE])
    fig, ax = _tight_grid(len(STEP_GAPS), len(REGION_KEYS), rows_needed(len(h), 3),
                          left=LEFT, right=0.14, wsp=0.54, hsp=0.42, top=0.24, bottom=0.40)
    for r, gap in enumerate(STEP_GAPS):
        lines = {"ActFlow (w=100)": {k: af_steps(k).stats(gap, TAU, n) for k in ACTFLOW_NFES}}
        for a in STEP_ONE:
            lines[a.label] = {1: a.stats(gap, TAU, n)}
        for label, st in lines.items():
            for k in sorted(st):
                if st[k] is not None:
                    log_stats("steps", label, "gap%.1f nfe%d" % (gap, k), st[k])
        for j, (key, title, ylab) in enumerate(REGION_KEYS):
            a = ax[r, j]
            a.set_xscale("log")
            for label, st in lines.items():
                xs = [k for k in sorted(st) if st[k] is not None]
                series(a, label, xs, [st[k][key] for k in xs], STEP_OFFSET.get(label, 0.0))
            xlab = "Sampling steps" if r == len(STEP_GAPS) - 1 else ""
            frame(a, LETTERS[r * len(REGION_KEYS) + j], r"%s ($\Delta$=%g)" % (title, gap),
                  xlab, ylab, ACTFLOW_NFES)
            a.set_xticklabels(["%d" % k for k in ACTFLOW_NFES])
            a.minorticks_off()
    finish(fig, out, h, 3)


# --------------------------------------------------------------- ablations

ABL_SETTINGS = (("drift", "Drifting", 2.0), ("drift", "Drifting", 6.0),
                ("priming", "Priming", 2.0), ("priming", "Priming", 6.0),
                ("flow1", "Flow, 1 step", 2.0), ("flow1", "Flow, 1 step", 6.0))
ABL_GROUPS = (
    ("Method", ((None, "Full method", "#D55E00"),)),
    ("Query", (("end", "Endpoint", "#E69F00"), ("seedonly", "Seed only", "#F0E442"),
               ("random", "Random direction", "#56B4E9"), ("knn", "kNN novelty", "#0072B2"),
               ("noanneal", "No annealing", "#CC79A7"))),
    ("Consolidation", (("nothin", "No thinning", "#009E73"),
                       ("nomarg", "No marginal", "#8C564B"),
                       ("probe", "No mixture", "#B2DF8A"))),
    ("No probe", (("rec", "Rec-F", "#4D4D4D"), ("recmix", "Rec-F + mixture", "#BDBDBD"))),
)
ABL_ARMS = tuple(arm[:2] for _, g in ABL_GROUPS for arm in g)
ABL_KEYS = (("cov", TAU, "Total coverage (%)"), ("island", TAU, "Component coverage (%)"),
            ("island", 0.01, r"Component, $\tau$=0.01 (%)"), ("val", TAU, "Validity (%)"))
ABL_TAUS = tuple(sorted({t for _, t, _ in ABL_KEYS}))
TOP_TICKS = (0, 50, 80, 90, 95, 99)


def top_scale(ax, ticks=TOP_TICKS):
    """A log axis on the distance to 100%, so differences near the top are spread out and the
    lower range is compressed."""
    ax.set_yscale("function", functions=(lambda y: -np.log(101.0 - np.minimum(y, 100.9)),
                                         lambda z: 101.0 - np.exp(-z)))
    ax.set_ylim(0, 100)
    ax.set_yticks(list(ticks))
    ax.set_yticklabels(["%g" % t for t in ticks])
    ax.minorticks_off()


def abl_positions():
    """x position of every arm, with a gap between groups."""
    xs, x = [], 0.0
    for gi, (_, g) in enumerate(ABL_GROUPS):
        if gi:
            x += 0.6
        for _ in g:
            xs.append(x)
            x += 1.0
    return xs


@lru_cache(maxsize=None)
def abl_stats(key, gap, n=NPTS):
    """Group statistics of every ablation arm of one paradigm at one gap, keyed by token and tau.
    Cached, since the ablations, where and conversion figures read the same runs."""
    st = {}
    for _, g in ABL_GROUPS:
        for token, label, _ in g:
            for t in ABL_TAUS:
                s = Arm(label, key, token).stats(gap, t, n)
                if s is not None:
                    st[(token, t)] = s
    return st


def panel_ablations(out=None, n=NPTS):
    """What works where, the same arms at gaps 2 and 6 for every one-step paradigm. Bars are the
    mean over seeds with one standard deviation and the seeds as dots, on a log axis in the
    distance to 100%. An arm that does not apply to a paradigm leaves a gap."""
    out = out or FIG / "panel_ablations.png"
    arms = [arm for _, g in ABL_GROUPS for arm in g]
    xs = abl_positions()
    h = [Patch(facecolor=c, edgecolor="black", lw=0.4, label=l) for _, l, c in arms]
    fig, ax = _tight_grid(len(ABL_KEYS), len(ABL_SETTINGS), rows_needed(len(h), 4),
                          left=LEFT, right=0.12, wsp=0.34, hsp=0.30, top=0.26, bottom=0.16)
    for c, (key, name, gap) in enumerate(ABL_SETTINGS):
        st = abl_stats(key, gap, n)
        for token, label, _ in arms:
            if (token, TAU) in st:
                log_stats("ablations", "%s %s" % (name, label), "gap%.1f" % gap, st[(token, TAU)])
        for r, (k, t, ylab) in enumerate(ABL_KEYS):
            a = ax[r, c]
            for x, (token, _, color) in zip(xs, arms):
                if (token, t) in st:
                    bar(a, x, st[(token, t)][k], 0.8, color)
            top_scale(a)
            frame(a, LETTERS[r * len(ABL_SETTINGS) + c], r"%s ($\Delta$=%g)" % (name, gap),
                  "", ylab if c == 0 else "", [], axis="y")
    finish(fig, out, h, 4)


WHERE_TITLES = ("Total coverage", "Component coverage", r"Component, $\tau$=0.01", "Validity")
ABL_SHORT = {"drift": "Drifting", "priming": "Priming", "flow1": "Flow"}
CELL = 0.34


def stars(p):
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def panel_where(out=None, n=NPTS):
    """What works where in one map. A cell is the mean change from the full method when one part
    is removed or replaced, for one paradigm and gap, with stars for a Welch test against the full
    method. Red is a loss and blue a gain, on a scale per metric. The first row is the full
    method's own value. A grey cell has no runs."""
    out = out or FIG / "panel_where.png"
    rows = [(None, "Full method (value)")] + [(token, label) for _, g in ABL_GROUPS[1:]
                                              for token, label, _ in g]
    sizes = [len(g) for _, g in ABL_GROUPS[1:]]
    cuts = np.cumsum([1] + sizes)[:-1] - 0.5
    spans, c0 = [], 0
    for key, g in groupby(ABL_SETTINGS, key=lambda s: s[0]):
        m = len(list(g))
        spans.append((key, c0, c0 + m))
        c0 += m
    nr, nc, nk = len(rows), len(ABL_SETTINGS), len(ABL_KEYS)
    left, wsp, top, bottom, right = 1.24, 0.20, 0.38, 0.84, 0.10
    cax_y = 0.36
    width = left + nk * nc * CELL + (nk - 1) * wsp + right
    height = top + nr * CELL + bottom
    fig = plt.figure(figsize=(width, height))
    st = {(key, gap): abl_stats(key, gap, n) for key, _, gap in ABL_SETTINGS}
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("0.93")
    for j, ((k, t, _), title) in enumerate(zip(ABL_KEYS, WHERE_TITLES)):
        D = np.full((nr, nc), np.nan)
        text = np.full((nr, nc), "", dtype=object)
        for c, (key, _, gap) in enumerate(ABL_SETTINGS):
            full = st[(key, gap)].get((None, t))
            if full is None:
                continue
            base = mean_sd(full[k])[0]
            text[0, c] = "%.0f" % base
            for r, (token, _) in enumerate(rows[1:], 1):
                s = st[(key, gap)].get((token, t))
                if s is None:
                    continue
                D[r, c] = mean_sd(s[k])[0] - base
                p = welch(s[k], full[k])[1]
                text[r, c] = (("%+.0f" if abs(D[r, c]) >= 9.5 else "%+.1f") % D[r, c]
                              + (stars(p) if np.isfinite(p) else ""))
        fin = np.abs(D[np.isfinite(D)])
        vmax = max(1.0, float(fin.max())) if fin.size else 1.0
        x0 = left + j * (nc * CELL + wsp)
        a = fig.add_axes([x0 / width, bottom / height, nc * CELL / width, nr * CELL / height])
        im = a.imshow(np.ma.masked_invalid(D), cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto",
                      interpolation="nearest")
        for r in range(nr):
            for c in range(nc):
                if text[r, c]:
                    dark = np.isfinite(D[r, c]) and abs(D[r, c]) > 0.6 * vmax
                    a.text(c, r, text[r, c], ha="center", va="center", fontsize=5.5,
                           color="white" if dark else "black",
                           fontweight="bold" if r == 0 else "normal")
        for y in cuts:
            a.axhline(y, color="white", lw=2.5)
        for key, c_lo, c_hi in spans:
            if c_lo:
                a.axvline(c_lo - 0.5, color="white", lw=2.5)
            a.text(0.5 * (c_lo + c_hi - 1), -0.65, ABL_SHORT[key], ha="center", va="bottom",
                   fontsize=7)
        a.set_xticks(range(nc))
        a.set_xticklabels(["%g" % g for _, _, g in ABL_SETTINGS])
        a.set_xlabel(r"Gap $\Delta$")
        a.set_yticks(range(nr))
        a.set_yticklabels([l for _, l in rows] if j == 0 else [])
        a.tick_params(length=0)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_title("(%s) %s" % (LETTERS[j], title), pad=13)
        if j == 0:
            tr = blended_transform_factory(fig.transFigure, a.transData)
            for (name, _), s0, m in zip(ABL_GROUPS[1:], cuts + 0.5, sizes):
                a.text(0.12 / width, s0 + 0.5 * (m - 1), name, transform=tr, rotation=90,
                       ha="center", va="center", fontsize=7)
        cax = fig.add_axes([(x0 + 0.1 * nc * CELL) / width, cax_y / height,
                            0.8 * nc * CELL / width, 0.07 / height])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=6.5, length=2)
        cb.outline.set_linewidth(0.4)
        cb.set_label("Change from full method (points)", fontsize=6.5)
    fig.text(0.12 / width, cax_y / height, "* p<0.05\n** p<0.01\nWelch test against\nthe full method",
             fontsize=6.5, va="center")
    finish(fig, out)


CONV_GAPS = (2.0, 6.0)
CONV_ROLES = ((None, "Selection", "s", True), ("end", "Endpoint", "o", False),
              ("seedonly", "Seed only", "^", False), ("rec", "Rec-F", "D", False))
CONV_KEYS = (("cov", "Total", "Total coverage (%)"),
             ("island", "Component", "Component coverage (%)"))


def panel_conversion(out=None, n=NPTS):
    """Query side against consolidation side, one small dot per run and a large marker per mean.
    The x axis counts queries that landed in the component, the y axis the coverage the generator
    kept. Color is the paradigm and the marker the query rule. The arrow runs from the endpoint
    query to selection. An arrow that rises converts queries into coverage, a flat one shows a
    paradigm limited by consolidation."""
    out = out or FIG / "panel_conversion.png"
    h = [Patch(color=STYLE[p.name]["color"], label=p.name) for p in PARADIGMS]
    h += [Line2D([], [], ls="none", marker=m, ms=5, color="black",
                 mfc="black" if filled else "white", label=l) for _, l, m, filled in CONV_ROLES]
    fig, ax = grid(len(CONV_KEYS), len(CONV_GAPS), rows_needed(len(h), 3))
    for c, gap in enumerate(CONV_GAPS):
        for p in PARADIGMS:
            color = STYLE[p.name]["color"]
            st = abl_stats(p.key, gap, n)
            for r, (k, _, _) in enumerate(CONV_KEYS):
                a, mean = ax[r, c], {}
                for token, _, m, filled in CONV_ROLES:
                    s = st.get((token, TAU))
                    if s is None:
                        continue
                    face = color if filled else "white"
                    a.scatter(s["hits"], s[k], s=12, marker=m, facecolors=face, edgecolors=color,
                              linewidths=0.7, alpha=0.55, zorder=3)
                    mx, my = mean_sd(s["hits"])[0], mean_sd(s[k])[0]
                    if np.isfinite(mx) and np.isfinite(my):
                        mean[token] = (mx, my)
                        a.scatter([mx], [my], s=42, marker=m, facecolors=face,
                                  edgecolors="black" if filled else color,
                                  linewidths=0.8 if filled else 1.4, zorder=4)
                if None in mean and "end" in mean:
                    a.annotate("", xy=mean[None], xytext=mean["end"], zorder=5,
                               arrowprops=dict(arrowstyle="->", color=color, lw=1.0,
                                               shrinkA=4, shrinkB=4))
    for r, (_, title, ylab) in enumerate(CONV_KEYS):
        for c, gap in enumerate(CONV_GAPS):
            a = ax[r, c]
            a.set_xscale("symlog", linthresh=10, linscale=0.6)
            frame(a, LETTERS[r * len(CONV_GAPS) + c], r"%s ($\Delta$=%g)" % (title, gap),
                  "Queries in component", ylab if c == 0 else "")
    finish(fig, out, h, 3)


# ---------------------------------------------------------------- frontier

ENDPOINT = {
    "drift": Arm("Endpoint (drifting)", "drift", "end"),
    "priming": Arm("Endpoint (Priming)", "priming", "end"),
    "flow1": Arm("Endpoint (flow, 1 step)", "flow1", "end"),
}
FRONTIER_ARMS = (DRIFT, ENDPOINT["drift"], PRIMING, ENDPOINT["priming"], FLOW1, ENDPOINT["flow1"])
FRONTIER_DX = {"drift": 0.0, "priming": -0.1, "flow1": 0.1}
FRONTIER_KEYS = (("travel", "Travel", "Mean travel to the query"),
                 ("probe_valid", "Probe validity", "Valid share of probes"),
                 ("hits", "Hits", "Queries in component"),
                 ("first", "First hit", "Query index"))


def panel_frontier(out=None, n=NPTS):
    """How the query rule moves the frontier, selection against the endpoint in every paradigm.
    Mean travel from seed to query, the valid share of probe queries, queries in the component and
    the first hit, against the gap. The dotted line is travel equal to the gap."""
    out = out or FIG / "panel_frontier.png"
    h = handles([a.label for a in FRONTIER_ARMS])
    fig, ax = grid(1, len(FRONTIER_KEYS), rows_needed(len(h), 3))
    for a in FRONTIER_ARMS:
        st = by_gap(a, GAPS, TAU, n)
        xs = sorted(st)
        for j, (key, _, _) in enumerate(FRONTIER_KEYS):
            if key in ("travel", "probe_valid"):
                vals = [[log_mean(d, key) for d in a.dirs(g)] for g in xs]
            else:
                vals = [st[g][key] for g in xs]
            series(ax[j], a.label, xs, vals, FRONTIER_DX[a.paradigm],
                   floor=key in ("hits", "first"))
            print("frontier   %-24s %-12s %s" % (a.label, key, "  ".join(
                "%g: %.3f" % (g, mean_sd(v)[0]) for g, v in zip(xs, vals))), flush=True)
    ax[0].plot(GAP_TICKS, GAP_TICKS, color=C_ABL_NP, ls=":", lw=0.9, zorder=0)
    ax[0].text(6.2, 0.2, r"travel $=\Delta$", color=C_ABL_NP, fontsize=6.5, ha="right",
               va="bottom")
    for j, (key, title, ylab) in enumerate(FRONTIER_KEYS):
        frame(ax[j], LETTERS[j], title, r"Gap $\Delta$", ylab, GAP_TICKS)
    for j in (2, 3):
        ax[j].set_yscale("log")
    ax[3].set_ylim(bottom=1.0)
    finish(fig, out, h, 3)

# --------------------------------------------------------------- threshold

THRESHOLD_ARMS = (DRIFT, PRIMING, FLOW1, AF1, AF100, AF13, REC["drift"])

def panel_threshold(out=None, n=NPTS, gap=2.0):
    """Coverage against the density threshold at gap 2, and component coverage across gaps at
    thresholds small enough to separate reach from mass allocation."""
    out = out or FIG / "panel_threshold.png"
    taus = tuple(THRESHOLDS)
    h = handles([a.label for a in THRESHOLD_ARMS])
    fig, ax = grid(1, 4, rows_needed(len(h), 4))
    for a in THRESHOLD_ARMS:
        ms = {t: a.metrics(gap, t, n) for t in taus}
        series(ax[0], a.label, taus, [[100 * m["cov"] for m in ms[t]] for t in taus])
        series(ax[1], a.label, taus, [[100 * m["island"] for m in ms[t]] for t in taus])
        for k, t in ((2, 0.01), (3, 0.02)):
            gap_series(ax[k], a.label, by_gap(a, GAPS, t, n, tag="tau%g" % t), "island")
    frame(ax[0], "a", r"Total ($\Delta$=2)", r"Density threshold $\tau$", "Total coverage (%)")
    frame(ax[1], "b", r"Component ($\Delta$=2)", r"Density threshold $\tau$",
          "Component coverage (%)")
    frame(ax[2], "c", r"Component, $\tau$=0.01", r"Gap $\Delta$", "Component coverage (%)",
          GAP_TICKS)
    frame(ax[3], "d", r"Component, $\tau$=0.02", r"Gap $\Delta$", "Component coverage (%)",
          GAP_TICKS)
    for a in ax[:2]:
        a.set_xscale("log")
        a.set_xticks(list(taus))
        a.set_xticklabels(["%g" % t if i % 2 == 0 else "" for i, t in enumerate(taus)])
        a.minorticks_off()
        a.axvline(TAU, color=C_ABL_NP, ls="--", lw=0.9, zorder=0)
    finish(fig, out, h, 4)


# ----------------------------------------------------------- VSD and GenBO

GAPS_DENSITY = (0.0, 1.0, 2.0)
BOXES = (5.5, 11.0, 22.0, 44.0)
PRIORS = (("pre", "Pretrain."), ("g0.5", r"$\mathcal{N}$(0.5)"), ("g1.0", r"$\mathcal{N}$(1)"),
          ("g2.0", r"$\mathcal{N}$(2)"), ("uni", "Uniform"))
DENSITY_METHODS = (("vsd", "VSD"), ("genbo", "GenBO"))
DENSITY_REFS = (DRIFT, PRIMING, FLOW1, AF100, REC["drift"])
GENBO_VARIANTS = (("GenBO (no regularizer)", None), (r"Reinit., $\lambda_0$=0", "0.0"),
                  (r"Regularizer, $\lambda_0$=0.01", "0.01"),
                  (r"Regularizer, $\lambda_0$=0.1", "0.1"))


def genbo_arm(label, reg, key):
    """GenBO under prior key. reg None is GenBO without refitting, otherwise the proposal is
    refit from the prior fit every round with the regularizer at strength reg."""
    if reg is None:
        pattern = "density/genbo_%s_gap{g}_s*" % key
    elif key == "pre":
        pattern = "density/genbo_refit_reg%s_gap{g}_s*" % reg
    else:
        pattern = "density/genbo_reg%s_%s_gap{g}_s*" % (reg, key)
    return Arm(label, pattern=pattern, kind="density")


def prior_arm(method, key):
    return Arm(dict(DENSITY_METHODS)[method], pattern="density/%s_%s_gap{g}_s*" % (method, key),
               kind="density")


def box_dirs(method, box):
    if method == "drift":
        return runs("drift", "box%.1f" % box, 2.0)
    return run_dirs("density/%s_uni_box%.1f_gap2.0_s*" % (method, box))


def panel_density(out=None, n=NPTS, gap=2.0):
    """Row 1, VSD and GenBO under each prior, with every paradigm and ActFlow as horizontal
    references. Row 2, the box sweep."""
    out = out or FIG / "panel_density.png"
    h = handles(["VSD", "GenBO"] + [a.label for a in DENSITY_REFS])
    fig, ax = grid(2, len(REGION_KEYS), rows_needed(len(h), 4))
    xs = list(range(len(PRIORS)))
    for method, label in DENSITY_METHODS:
        have, vals = [], {k: [] for k, _, _ in REGION_KEYS}
        for i, (key, _) in enumerate(PRIORS):
            s = prior_arm(method, key).stats(gap, TAU, n)
            if s is None:
                continue
            log_stats("prior", label, key, s)
            have.append(i)
            for k, _, _ in REGION_KEYS:
                vals[k].append(s[k])
        for j, (k, _, _) in enumerate(REGION_KEYS):
            series(ax[0, j], label, have, vals[k])
    refs = {a.label: a.stats(gap, TAU, n) for a in DENSITY_REFS}
    for j, (k, title, ylab) in enumerate(REGION_KEYS):
        for label, s in refs.items():
            if s is not None:
                reference(ax[0, j], label, mean_sd(s[k])[0])
        frame(ax[0, j], LETTERS[j], r"%s ($\Delta$=%g)" % (title, gap), r"Prior $p_0$", ylab, xs)
        ax[0, j].set_xticklabels([name for _, name in PRIORS], rotation=30, ha="right",
                                 rotation_mode="anchor")

    for method, label in (("drift", DRIFT.label),) + DENSITY_METHODS:
        bx, vals = [], {k: [] for k, _, _ in REGION_KEYS}
        for b in BOXES:
            s = group_stats(box_dirs(method, b), gap, TAU, 1.0, n,
                            kind=None if method == "drift" else "density")
            if s is None:
                continue
            log_stats("box", label, "%g" % b, s)
            bx.append(b)
            for k, _, _ in REGION_KEYS:
                vals[k].append(s[k])
        for j, (k, _, _) in enumerate(REGION_KEYS):
            series(ax[1, j], label, bx, vals[k])
    for j, (_, title, ylab) in enumerate(REGION_KEYS):
        ax[1, j].set_xscale("log")
        frame(ax[1, j], LETTERS[len(REGION_KEYS) + j], "%s, box" % title, "Box half-width", ylab,
              BOXES)
        ax[1, j].set_xticklabels(["%g" % b for b in BOXES])
        ax[1, j].minorticks_off()
    finish(fig, out, h, 4)


def panel_genbo(out=None, n=NPTS, gap=2.0):
    """GenBO with and without its regularizer under each prior, against every paradigm and
    ActFlow as horizontal references."""
    out = out or FIG / "panel_genbo.png"
    labels = [label for label, _ in GENBO_VARIANTS]
    h = handles(labels + [a.label for a in DENSITY_REFS])
    fig, ax = grid(1, len(REGION_KEYS), rows_needed(len(h), 3), pad=0.25)
    xs = list(range(len(PRIORS)))
    offs = np.linspace(-0.12, 0.12, len(GENBO_VARIANTS))
    for (label, reg), dx in zip(GENBO_VARIANTS, offs):
        have, vals = [], {k: [] for k, _, _ in REGION_KEYS}
        for i, (key, _) in enumerate(PRIORS):
            s = genbo_arm(label, reg, key).stats(gap, TAU, n)
            if s is None:
                continue
            log_stats("genbo", label, key, s)
            have.append(i)
            for k, _, _ in REGION_KEYS:
                vals[k].append(s[k])
        for j, (k, _, _) in enumerate(REGION_KEYS):
            series(ax[j], label, have, vals[k], dx)
    refs = {a.label: a.stats(gap, TAU, n) for a in DENSITY_REFS}
    for j, (k, title, ylab) in enumerate(REGION_KEYS):
        for label, s in refs.items():
            if s is not None:
                reference(ax[j], label, mean_sd(s[k])[0])
        frame(ax[j], LETTERS[j], r"%s ($\Delta$=%g)" % (title, gap), r"Prior $p_0$", ylab, xs)
        ax[j].set_xticklabels([name for _, name in PRIORS], rotation=30, ha="right",
                              rotation_mode="anchor")
    finish(fig, out, h, 3)


# ------------------------------------------------------------------- driver

FIGURES = (("toy", toy_figure), ("curves", panel_curves), ("results", panel_results),
           ("paradigms", panel_paradigms), ("steps", panel_steps),
           ("ablations", panel_ablations), ("where", panel_where),
           ("conversion", panel_conversion), ("frontier", panel_frontier),
           ("threshold", panel_threshold), ("density", panel_density), ("genbo", panel_genbo))

def main():
    set_style()
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in FIGURES:
        if which in (name, "all"):
            fn()


if __name__ == "__main__":
    main()
