# drift/figures_toy.py
'''
Figures for the 2D benchmark. Every method is an Arm, a run family scored at a number of
sampling steps, so covering in one-step drifting, one-step Priming and flow at 1, 10 and 100
steps, each paradigm's Rec-F, and the released ActFlow sampled at 1, 10 and 100 steps sit in the
same panels wherever their runs exist.

CUDA_VISIBLE_DEVICES="" pixi run --frozen --no-install python -m expanse.figures_toy <name>
  toy          support pictures at gaps 1, 2, 4 and 6 for every method
  curves       coverage and validity over training at gaps 1, 2 and 4, and the validity frontier
  results      every method at every gap, one-step methods and multi-step methods in two rows
  paradigms    each paradigm's covering against its Rec-F, ActFlow at the same steps and at 100
  steps        coverage against sampling steps, ActFlow at 1 to 100 steps against the covering
  invariance   Rec-F, Rec-F + mixture, probe, probe + mixture for every paradigm, gaps 1 and 2
  mechanism    pull marginal and mixture for drifting at gaps 2 4 6, Priming covers at gaps 1 2
  ablations    probe parts and directions for drifting, Priming and one-step flow at gap 2
  controls     occupancy ascent against random and kNN directions, gaps 0 1 2
  sweeps       travel and seed scale at gap 2
  threshold    density threshold at gap 2 and component coverage across gaps at small thresholds
  density      VSD and GenBO priors and the box sweep, against every paradigm
  genbo        GenBO with its regularizer, against every paradigm
  all
'''
import sys
from collections import namedtuple

import numpy as np
from matplotlib.patches import Patch

from expanse.evaluate import THRESHOLDS
from expanse.figures import (ACTFLOW_NFES, C_ABL_NP, C_OURS_LL, CKPTS, FIG, LETTERS, LW, NPTS,
                           STYLE, TAU, Arm, alpha_sweep, bar, finish, frame, grid, group_stats,
                           handles, histogram, island_queries, last_iter, load_args, log_stats,
                           mean_sd, metrics, panel_title, point, pre_dirs, reference, rows_needed,
                           run_dirs, runs, series, set_style, sty, support_panel, swatches)

GAPS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
SUB = (0.0, 1.0, 2.0, 4.0, 6.0)
HELD = (1.5, 2.5, 3.0, 5.0)
HELD_SHADE = "0.9"
GAP_TICKS = (0, 1, 2, 3, 4, 5, 6)
REGION_KEYS = (("cov", "Total", "Total coverage (%)"),
               ("island", "Component", "Component coverage (%)"),
               ("val", "Validity", "Validity (%)"))

# ------------------------------------------------------------------- arms

DRIFT = Arm("Drifting", "drift")
DRIFT_ALPHA = Arm(r"Drifting ($\alpha$=1.25)", "drift", alpha=1.25)
PRIMING = Arm("Priming", "priming")
FLOW1 = Arm("Flow, 1 step", "flow1")
FLOW10 = Arm("Flow, 10 steps", "flow10")
FLOW100 = Arm("Flow, 100 steps", "flow100")
AF1 = Arm("ActFlow, 1 step", "af", "w100", nfe=1)
AF10 = Arm("ActFlow, 10 steps", "af", "w100", nfe=10)
AF100 = Arm("ActFlow, 100 steps", "af", "w100")
AF13 = Arm("ActFlow (w=13)", "af", "w13")
AFREC = Arm("ActFlow (no uncertainty)", "af", "rec")
REC = {
    "drift": Arm("Rec-F (drifting)", "drift", "rec"),
    "priming": Arm("Rec-F (Priming)", "priming", "rec"),
    "flow1": Arm("Rec-F (flow, 1 step)", "flow1", "rec"),
    "flow10": Arm("Rec-F (flow, 10 steps)", "flow10", "rec"),
    "flow100": Arm("Rec-F (flow, 100 steps)", "flow100", "rec"),
}

# Each paradigm's covering, its Rec-F, and ActFlow sampled at the same number of steps.
Paradigm = namedtuple("Paradigm", "key name method rec actflow")
PARADIGMS = (
    Paradigm("drift", "Drifting", DRIFT, REC["drift"], AF1),
    Paradigm("priming", "Priming", PRIMING, REC["priming"], AF1),
    Paradigm("flow1", "Flow, 1 step", FLOW1, REC["flow1"], AF1),
    Paradigm("flow10", "Flow, 10 steps", FLOW10, REC["flow10"], AF10),
    Paradigm("flow100", "Flow, 100 steps", FLOW100, REC["flow100"], AF100),
)


def af_steps(nfe):
    """The released ActFlow (w=100) sampled with nfe steps. 100 is the steps it trained with."""
    return Arm("ActFlow (w=100)", "af", "w100", nfe=None if nfe == 100 else nfe)


# ----------------------------------------------------------------- helpers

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
    ax.plot(x, mu, lw=LW, **st)
    if Y.shape[0] > 1:
        sd = np.nanstd(Y, 0, ddof=1)
        ax.fill_between(x, mu - sd, mu + sd, color=st["color"], alpha=0.16, lw=0)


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
TOY_ARMS = (None, REC["drift"], AF1, AF100, DRIFT, PRIMING, FLOW1, FLOW10, FLOW100)


def toy_figure(out=None, n=NPTS, tau=TAU):
    """Density support at tau of the first seed of every method. None is the pre-trained model."""
    out = out or FIG / "panel_toy.png"
    fig, ax = grid(len(TOY_GAPS), len(TOY_ARMS))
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

CURVE_GAPS = (1.0, 2.0, 4.0)
CURVE_ARMS = (DRIFT, PRIMING, FLOW1, FLOW10, FLOW100, AF1, AF10, AF100, AF13, REC["drift"])
CURVE_COLS = (("Total", "Iteration", "Total coverage (%)"),
              ("Validity", "Iteration", "Validity (%)"),
              ("Component", "Iteration", "Component coverage (%)"),
              ("Total frontier", "Total coverage (%)", "Validity (%)"),
              ("Component frontier", "Component coverage (%)", "Validity (%)"))


def panel_curves(out=None, n=NPTS, tau=TAU):
    out = out or FIG / "panel_curves.png"
    h = handles(["Pre-trained"] + [a.label for a in CURVE_ARMS])
    fig, ax = grid(len(CURVE_GAPS), len(CURVE_COLS), rows_needed(len(h), 4))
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
                a_tv.plot(f["cov"], f["val"], lw=LW, zorder=4, **sty(a.label, ms=3))
                a_cv.plot(f["island"], f["val"], lw=LW, zorder=4, **sty(a.label, ms=3))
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
                  r"%s ($\Delta$=%g)" % (title, gap), xlab, ylab)
    finish(fig, out, h, 4)


# ----------------------------------------------------------------- results

ONE_STEP = (DRIFT, DRIFT_ALPHA, PRIMING, FLOW1, AF1, REC["drift"])
MULTI_STEP = (FLOW10, FLOW100, AF10, AF100, AF13, AFREC, DRIFT)
RESULT_ROWS = (("1 step", ONE_STEP), (r"$\geq$10 steps", MULTI_STEP))
RESULT_KEYS = REGION_KEYS + (("first", "First hit", "Query index"),)


def panel_results(out=None, n=NPTS):
    """Row 1 compares the one-step methods with ActFlow sampled in one step, row 2 the multi-step
    methods with ActFlow at 10 and 100 steps, with one-step drifting as the reference."""
    out = out or FIG / "panel_results.png"
    labels = unique([a.label for _, arms in RESULT_ROWS for a in arms])
    h = handles(labels) + [Patch(color=HELD_SHADE, label="Held-out gap")]
    fig, ax = grid(len(RESULT_ROWS), len(RESULT_KEYS), rows_needed(len(h), 4))
    for r, (row, arms) in enumerate(RESULT_ROWS):
        for a in arms:
            st = by_gap(a, GAPS, TAU, n, tag="results")
            for j, (key, _, _) in enumerate(RESULT_KEYS):
                if key == "first" and not a.trains():
                    continue
                gap_series(ax[r, j], a.label, st, key, floor=(key == "first"))
        for j, (_, title, ylab) in enumerate(RESULT_KEYS):
            shade_held(ax[r, j])
            frame(ax[r, j], LETTERS[r * len(RESULT_KEYS) + j], "%s, %s" % (title, row),
                  r"Gap $\Delta$", ylab, GAP_TICKS)
        ax[r, -1].set_yscale("log")
    finish(fig, out, h, 4)


# --------------------------------------------------------------- paradigms

PARADIGM_ROWS = (("cov", TAU, "Total coverage (%)"),
                 ("island", TAU, "Component coverage (%)"),
                 ("island", 0.01, r"Component, $\tau$=0.01 (%)"),
                 ("val", TAU, "Validity (%)"))


def panel_paradigms(out=None, n=NPTS):
    """One column per paradigm. Roles share a style across columns, so color reads as role."""
    out = out or FIG / "panel_paradigms.png"
    roles = ("Expanse", "Rec-F", "ActFlow, matched steps", "ActFlow, 100 steps")
    h = handles(roles, ("Covering", "Rec-F", "ActFlow at the same steps", "ActFlow, 100 steps"))
    fig, ax = grid(len(PARADIGM_ROWS), len(PARADIGMS), rows_needed(len(h), 4))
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
            frame(ax[r, c], LETTERS[r * len(PARADIGMS) + c], p.name, r"Gap $\Delta$", ylab, SUB)
    finish(fig, out, h, 4)


# ------------------------------------------------------------ sampling steps

STEP_GAPS = (1.0, 2.0, 4.0, 6.0)
STEP_FLOWS = ((1, FLOW1, REC["flow1"]), (10, FLOW10, REC["flow10"]),
              (100, FLOW100, REC["flow100"]))
STEP_OFFSET = {"Drifting": 0.1, "Priming": -0.1}


def panel_steps(out=None, n=NPTS):
    """Coverage against sampling steps. ActFlow is sampled at 1 to 100 steps from its 100-step
    checkpoints, flow covering and its Rec-F are trained at 1, 10 and 100 steps, drifting and
    Priming are one-step generators."""
    out = out or FIG / "panel_steps.png"
    labels = ("Drifting", "Priming", "Flow", "Rec-F (flow)", "ActFlow (w=100)")
    h = handles(labels, ("Drifting", "Priming", "Flow, covering", "Flow, Rec-F",
                         "ActFlow (w=100)"))
    fig, ax = grid(len(STEP_GAPS), len(REGION_KEYS), rows_needed(len(h), 3))
    for r, gap in enumerate(STEP_GAPS):
        lines = {
            "ActFlow (w=100)": {k: af_steps(k).stats(gap, TAU, n) for k in ACTFLOW_NFES},
            "Flow": {k: m.stats(gap, TAU, n) for k, m, _ in STEP_FLOWS},
            "Rec-F (flow)": {k: rec.stats(gap, TAU, n) for k, _, rec in STEP_FLOWS},
            "Drifting": {1: DRIFT.stats(gap, TAU, n)},
            "Priming": {1: PRIMING.stats(gap, TAU, n)},
        }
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
            frame(a, LETTERS[r * len(REGION_KEYS) + j], r"%s ($\Delta$=%g)" % (title, gap),
                  "Sampling steps", ylab, ACTFLOW_NFES)
            a.set_xticklabels(["%d" % k for k in ACTFLOW_NFES])
            a.minorticks_off()
    finish(fig, out, h, 3)


# -------------------------------------------------------------- invariance

INV_GAPS = (1.0, 2.0)
INV_COVERS = (("rec", "Rec-F"), ("recmix", "Rec-F + mixture"), ("probe", "Probe"),
              ("full", "Probe + mixture"))
INV_ARMS = {
    "drift": {"rec": "rec", "recmix": "recmix", "probe": "probe", "full": None},
    "priming": {"rec": "rec", "recmix": "recmix", "probe": "probe", "full": None},
    "flow1": {"rec": "rec", "probe": None},
    "flow10": {"rec": "rec", "probe": None},
    "flow100": {"rec": "rec", "probe": None},
}
INV_TESTS = (("probe", "rec"), ("full", "recmix"), ("full", "rec"))


def inv_arm(p, cover):
    if cover not in INV_ARMS[p]:
        return None
    return Arm(cover, p, INV_ARMS[p][cover])


def inv_dirs(p, cover, g):
    a = inv_arm(p, cover)
    return [] if a is None else a.dirs(g)


def panel_invariance(out=None, n=NPTS):
    """Bars per paradigm and cover. The dashed line over each paradigm is ActFlow sampled at the
    paradigm's number of steps."""
    out = out or FIG / "panel_invariance.png"
    ref = "ActFlow, matched steps"
    h = swatches([c[1] for c in INV_COVERS]) + handles([ref], ["ActFlow at the same steps"])
    fig, ax = grid(len(INV_GAPS), len(REGION_KEYS), rows_needed(len(h), 3), pad=0.25)
    w = 0.8 / len(INV_COVERS)
    for r, g in enumerate(INV_GAPS):
        st, af = {}, {}
        for p in PARADIGMS:
            for c, label in INV_COVERS:
                a = inv_arm(p.key, c)
                s = None if a is None else a.stats(g, TAU, n)
                if s is None:
                    continue
                st[(p.key, c)] = s
                log_stats("invariance", "%s %s" % (p.name, label), "gap%.1f" % g, s)
            af[p.key] = p.actflow.stats(g, TAU, n)
        for j, (key, title, ylab) in enumerate(REGION_KEYS):
            a = ax[r, j]
            for i, p in enumerate(PARADIGMS):
                for k, (c, label) in enumerate(INV_COVERS):
                    if (p.key, c) in st:
                        x = i + (k - (len(INV_COVERS) - 1) / 2) * w
                        bar(a, x, st[(p.key, c)][key], w, STYLE[label]["color"])
                if af[p.key] is not None:
                    reference(a, ref, mean_sd(af[p.key][key])[0], i - 0.45, i + 0.45)
            frame(a, LETTERS[len(REGION_KEYS) * r + j], r"%s ($\Delta$=%g)" % (title, g), "",
                  ylab, range(len(PARADIGMS)), axis="y")
            a.set_xticklabels([p.name for p in PARADIGMS], rotation=30, ha="right",
                              rotation_mode="anchor")
    finish(fig, out, h, 3)


# --------------------------------------------------------------- mechanism

MECH_GAPS = (2.0, 4.0, 6.0)
MECH_ARMS = (Arm("Marginal, mixture", "drift"), Arm("Marginal", "drift", "probe"),
             Arm("No marginal, mixture", "drift", "nomarg"),
             Arm("No marginal", "drift", "nomarg_probe"), REC["drift"], AF1)
PUSH_GAPS = (1.0, 2.0)
PUSH_ARMS = (Arm("Rec-F", "priming", "rec"), Arm("Rec-F + mixture", "priming", "recmix"),
             Arm("Probe", "priming", "probe"), Arm("Probe + mixture", "priming"))
PUSH_NAMES = ("Priming Rec-F", "Priming Rec-F + mixture", "Priming probe",
              "Priming probe + mixture")


def panel_mechanism(out=None, n=NPTS):
    """Row 1, drifting with and without the pull marginal and the mixture. Row 2, the Priming
    covers with rejections through unbalanced OT, against ActFlow sampled in one step."""
    out = out or FIG / "panel_mechanism.png"
    h = handles([a.label for a in MECH_ARMS]) + swatches([a.label for a in PUSH_ARMS],
                                                         PUSH_NAMES)
    fig, ax = grid(2, len(REGION_KEYS), rows_needed(len(h), 4))
    for a in MECH_ARMS:
        st = by_gap(a, MECH_GAPS, TAU, n, tag="mechanism")
        for j, (key, _, _) in enumerate(REGION_KEYS):
            gap_series(ax[0, j], a.label, st, key)
    for j, (_, title, ylab) in enumerate(REGION_KEYS):
        frame(ax[0, j], LETTERS[j], "Drifting, %s" % title.lower(), r"Gap $\Delta$", ylab,
              MECH_GAPS)

    w = 0.8 / len(PUSH_ARMS)
    for k, a in enumerate(PUSH_ARMS):
        st = by_gap(a, PUSH_GAPS, TAU, n, tag="mechanism Priming")
        for gi, g in enumerate(PUSH_GAPS):
            if g not in st:
                continue
            for j, (key, _, _) in enumerate(REGION_KEYS):
                bar(ax[1, j], gi + (k - (len(PUSH_ARMS) - 1) / 2) * w, st[g][key], w,
                    STYLE[a.label]["color"])
    af = by_gap(AF1, PUSH_GAPS, TAU, n)
    for j, (key, title, ylab) in enumerate(REGION_KEYS):
        for gi, g in enumerate(PUSH_GAPS):
            if g in af:
                reference(ax[1, j], AF1.label, mean_sd(af[g][key])[0], gi - 0.45, gi + 0.45)
        frame(ax[1, j], LETTERS[len(REGION_KEYS) + j], "Priming, %s" % title.lower(), "", ylab,
              range(len(PUSH_GAPS)), axis="y")
        ax[1, j].set_xticklabels([r"$\Delta$=%g" % g for g in PUSH_GAPS])
    finish(fig, out, h, 4)


# --------------------------------------------------------------- ablations

ABL_PARADIGMS = PARADIGMS[:3]
ABL_ARMS = ((None, "Full probe"), ("noprobe", "No probe"), ("seedonly", "Seed only"),
            ("prioronly", "Prior only"), ("noanneal", "No annealing"),
            ("nothin", "No thinning"), ("random", "Random direction"),
            ("knn", "kNN novelty"))


def panel_ablations(out=None, n=NPTS, gap=2.0):
    """Probe ablations for the three one-step paradigms, against ActFlow sampled in one step."""
    out = out or FIG / "panel_ablations.png"
    h = swatches([label for _, label in ABL_ARMS]) + handles([AF1.label])
    fig, ax = grid(2, len(ABL_PARADIGMS), rows_needed(len(h), 4))
    keys = (("island", "Component coverage (%)"), ("cov", "Total coverage (%)"))
    af = AF1.stats(gap, TAU, n)
    for c, p in enumerate(ABL_PARADIGMS):
        for i, (token, label) in enumerate(ABL_ARMS):
            s = Arm(label, p.key, token).stats(gap, TAU, n)
            if s is None:
                continue
            log_stats("ablations", "%s %s" % (p.name, label), "gap%.1f" % gap, s)
            for r, (key, _) in enumerate(keys):
                bar(ax[r, c], i, s[key], 0.7, STYLE[label]["color"])
        for r, (key, ylab) in enumerate(keys):
            if af is not None:
                reference(ax[r, c], AF1.label, mean_sd(af[key])[0])
            frame(ax[r, c], LETTERS[r * len(ABL_PARADIGMS) + c], p.name, "", ylab, [],
                  axis="y")
    finish(fig, out, h, 4)


# ---------------------------------------------------------------- controls

CONTROL_GAPS = (0.0, 1.0, 2.0)
CONTROL_ARMS = (Arm("Occupancy ascent", "drift"), Arm("Random direction", "drift", "random"),
                Arm("kNN novelty", "drift", "knn"), REC["drift"], AF1, AF100)
CONTROL_OFFSET = np.linspace(-0.08, 0.08, len(CONTROL_ARMS))


def panel_controls(out=None, n=NPTS):
    out = out or FIG / "panel_controls.png"
    h = handles([a.label for a in CONTROL_ARMS])
    fig, ax = grid(1, 3, rows_needed(len(h), 3))
    for a, dx in zip(CONTROL_ARMS, CONTROL_OFFSET):
        st = by_gap(a, CONTROL_GAPS, TAU, n, tag="controls")
        gap_series(ax[0], a.label, st, "island", dx)
        if a.trains():
            gap_series(ax[1], a.label, st, "hits", dx, floor=True)
            gap_series(ax[2], a.label, st, "first", dx, floor=True)
    frame(ax[0], "a", "Component coverage", r"Gap $\Delta$", "Component coverage (%)",
          CONTROL_GAPS)
    frame(ax[1], "b", "Hits in component", r"Gap $\Delta$", "Queries in component",
          CONTROL_GAPS)
    frame(ax[2], "c", "First hit", r"Gap $\Delta$", "Query index", CONTROL_GAPS)
    ax[0].set_ylim(0, 100)
    for a in ax[1:]:
        a.set_yscale("log")
        a.set_ylim(bottom=1)
    finish(fig, out, h, 3)


# ------------------------------------------------------------------ sweeps

def seed_scale(a):
    h = a.get("probe_seed_h")
    return h if h is not None and h >= 0 else a["probe_h_max"]


SWEEPS = (
    ("drift_tr*_sh0_gap%s_s*", lambda a: a["probe_steps"] * a["probe_step"],
     r"Travel $\rho=K\delta$ ($\sigma_0$=0)", "Travel"),
    ("drift_sh*_tr0_gap%s_s*", seed_scale, r"Seed scale $\sigma_0$ ($\rho$=0)", "Seed"),
)


def reach_groups(pattern, xkey):
    groups = {}
    for d in run_dirs("drift/" + pattern):
        groups.setdefault(round(float(xkey(load_args(d))), 4), []).append(d)
    return groups


def panel_sweeps(out=None, n=NPTS, gap=2.0):
    out = out or FIG / "panel_sweeps.png"
    fig, ax = grid(1, 4)
    for k, (pat, xkey, xlab, name) in enumerate(SWEEPS):
        groups = reach_groups(pat % ("%.1f" % gap), xkey)
        xs = sorted(groups)
        print("%s sweep: %d levels" % (name, len(xs)), flush=True)
        if not xs:
            continue
        q = [[island_queries(d, gap) for d in groups[x]] for x in xs]
        c = [[100 * metrics(d, "last.pt", TAU, 1.0, n, gap=gap)["island"] for d in groups[x]]
             for x in xs]
        width = 0.6 * min(np.diff(xs)) if len(xs) > 1 else 0.1
        series(ax[2 * k], "Drifting", xs, c)
        for x, v in zip(xs, q):
            bar(ax[2 * k + 1], x, v, width, C_OURS_LL)
        ax[2 * k].set_ylim(bottom=-5)
        ax[2 * k + 1].set_yscale("symlog", linthresh=1.0)
        ax[2 * k + 1].set_ylim(bottom=0)
        if k == 0:
            ax[0].set_xlim(1.5, 2.6)
            ax[1].set_xlim(1.5, 2.6)
        frame(ax[2 * k], "ac"[k], "%s, coverage" % name, xlab, "Component coverage (%)")
        frame(ax[2 * k + 1], "bd"[k], "%s, queries" % name, xlab, r"Queries in $C$")
    finish(fig, out)


# --------------------------------------------------------------- threshold

THRESHOLD_ARMS = (DRIFT, PRIMING, FLOW1, FLOW10, FLOW100, AF1, AF10, AF100, AF13, REC["drift"])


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

    for method, label in (("drift", "Drifting"),) + DENSITY_METHODS:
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
           ("invariance", panel_invariance), ("mechanism", panel_mechanism),
           ("ablations", panel_ablations), ("controls", panel_controls),
           ("sweeps", panel_sweeps), ("threshold", panel_threshold),
           ("density", panel_density), ("genbo", panel_genbo))


def main():
    set_style()
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in FIGURES:
        if which in (name, "all"):
            fn()


if __name__ == "__main__":
    main()