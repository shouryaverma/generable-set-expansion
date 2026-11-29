# drift/figures.py
'''
Shared layer for expanse.figures_toy, expanse.figures_qm9 and expanse.dump_numbers.

  style and layout   set_style, grid, frame, panel_title, finish, handles, swatches, inset_legend
  drawing            series, bar, point, reference, support_panel
  statistics         mean_sd, welch, fmt, log_stats, log_welch
  2D benchmark       Arm, histogram, metrics, group_stats, alpha_sweep, run_dirs, runs, pre_dirs

Every figure is built on grid(), so panel size, margins and fonts are identical everywhere.
A histogram is cached per run, checkpoint, alpha, sample count, gap and number of sampling
steps, and is drawn again when its checkpoint was written after the cache entry, so a rerun
under an old name never reuses the old samples.
'''
import hashlib
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy.stats import ttest_ind

from expanse.evaluate import (finished, run_kind, run_stats, sample_actflow, sample_density,
                            sample_drift)
from expanse.core import build_domain, build_grid, grid_bounds

ROOT = Path(__file__).resolve().parent.parent
EXP = Path(os.environ.get("EXPANSE_EXP", ROOT / "experiments")).resolve()
FIG = Path(os.environ.get("EXPANSE_FIG", ROOT / "figures")).resolve()
HCACHE = EXP / "results" / "hist_cache"

TAU = 0.05
NPTS = 200_000
ALPHAS = (1.0, 1.111, 1.25, 1.429, 1.667, 2.0)
ACTFLOW_NFES = (1, 5, 10, 50, 100)
CKPTS = [0, 100, 200, 300, 400]
LETTERS = "abcdefghijklmnopqrstuvwxyz"

# ------------------------------------------------------------------- layout
# All lengths in inches. Every panel is a SIDE x SIDE square.

SIDE = 1.2
LEFT, RIGHT, WSP, HSP = 0.58, 0.25, 0.68, 0.80
TOP, BOTTOM = 0.30, 0.45
LEGEND_ROW = 0.19
TITLE_ROW = 0.28
LW = 1.3
CAP = 1.5

C_PRE = "cornflowerblue"
C_ACT_SDE = "#B39DDB"
C_ACT_ODE = "#6A3D9A"
C_OURS = "red"
C_OURS_L = "lightcoral"
C_OURS_LL = "pink"
C_TEACH = "cornflowerblue"
C_ABL_NP = "dimgray"
C_RECF = "olivedrab"

# One color per paradigm. ActFlow runs from light to dark purple with the number of steps.
C_DRIFT = C_OURS
C_PRIMING = "#E377C2"
C_FLOW1 = "#2CA02C"
C_FLOW10 = "#17BECF"
C_FLOW100 = "#1F77B4"
C_AF1 = "#BC80BD"
C_AF10 = "#9467BD"
C_AF100 = C_ACT_ODE
C_AF13 = C_ACT_SDE


def _s(color, ls="-", marker="o", ms=4):
    return dict(color=color, ls=ls, marker=marker, ms=ms)


def _r(color):
    """Rec-F of a paradigm, the paradigm's color with a dotted line and open markers."""
    return dict(color=color, ls=":", marker="D", ms=4, mfc="white")


STYLE = {
    "Pre-trained": _s(C_PRE, "--", "*"),
    "Teacher": _s(C_TEACH, "--", "*", 6),
    # ActFlow, the released method, sampled at 1, 10 and 100 steps
    "ActFlow": _s(C_ACT_ODE, "-", "^"),
    "ActFlow (w=100)": _s(C_ACT_ODE, "-", "^"),
    "ActFlow (w=13)": _s(C_AF13, "-.", "v"),
    "ActFlow (100 NFE)": _s(C_ACT_SDE, "--", "o"),
    "ActFlow (no uncertainty)": _s(C_ACT_SDE, ":", "x"),
    "ActFlow, 1 step": _s(C_AF1, ":", "^"),
    "ActFlow, 10 steps": _s(C_AF10, "--", "^"),
    "ActFlow, 100 steps": _s(C_AF100, "-", "^"),
    "ActFlow, matched steps": _s(C_AF10, "--", "^"),
    # covering in each paradigm
    "Expanse": _s(C_OURS, "-", "s"),
    r"Expanse ($\alpha$=1.25)": _s(C_OURS_L, "--", "o"),
    "Expanse (no probe)": _s(C_OURS_L, "--", "o"),
    "Drifting": _s(C_DRIFT, "-", "s"),
    r"Drifting ($\alpha$=1.25)": _s(C_OURS_L, "--", "o"),
    "Priming": _s(C_PRIMING, "-", "o"),
    "Flow": _s(C_FLOW100, "-", "D"),
    "Flow, 1 step": _s(C_FLOW1, "-", "^"),
    "Flow, 10 steps": _s(C_FLOW10, "-", "v"),
    "Flow, 100 steps": _s(C_FLOW100, "-", "D"),
    # Rec-F, generic and per paradigm
    "Rec-F": _s(C_RECF, "-", "D"),
    "Rec-F (drifting)": _r(C_DRIFT),
    "Rec-F (Priming)": _r(C_PRIMING),
    "Rec-F (flow)": _r(C_FLOW100),
    "Rec-F (flow, 1 step)": _r(C_FLOW1),
    "Rec-F (flow, 10 steps)": _r(C_FLOW10),
    "Rec-F (flow, 100 steps)": _r(C_FLOW100),
    # covers of the invariance and mechanism figures
    "Rec-F + mixture": _s("darkseagreen", "-.", "o"),
    "Rec-F + probe": _s("darkorange", "--", "P"),
    "Probe": _s(C_OURS_L, "--", "o"),
    "Probe + mixture": _s(C_OURS, "-", "s"),
    # pull marginal and mixture
    "Marginal, mixture": _s(C_OURS, "-", "s"),
    "Marginal": _s(C_OURS_L, "--", "o"),
    "No marginal, mixture": _s(C_ABL_NP, "-", "x"),
    "No marginal": _s("silver", ":", "v"),
    # probe ablations and directions
    "Full probe": _s(C_OURS, "-", "s"),
    "Occupancy ascent": _s(C_OURS, "-", "s"),
    "No probe": _s(C_ABL_NP, ":", "x"),
    "Seed only": _s("#8C564B", "--", "o"),
    "Prior only": _s(C_TEACH, "-.", "^"),
    "No annealing": _s(C_OURS_L, ":", "v"),
    "No thinning": _s(C_OURS_LL, "-", "D"),
    "Random direction": _s("silver", "--", "x"),
    "kNN novelty": _s("darkkhaki", "-.", "D"),
    # density baselines
    "VSD": _s("teal", "-", "o"),
    "GenBO": _s("goldenrod", "--", "v"),
    "GenBO (no regularizer)": _s(C_ABL_NP, ":", "x"),
    r"Reinit., $\lambda_0$=0": _s("goldenrod", "-", "o"),
    r"Regularizer, $\lambda_0$=0.01": _s("darkgoldenrod", "--", "v"),
    r"Regularizer, $\lambda_0$=0.1": _s("saddlebrown", "-.", "^"),
}


def sty(label, **over):
    return {**STYLE[label], **over}


# -------------------------------------------------------------- style, layout

def set_style():
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8,
        "axes.linewidth": 0.7,
    })


def rows_needed(n, ncol):
    return max(1, -(-n // ncol))


def grid(nrows, ncols, legend_rows=0, title=None, pad=0.0):
    """Square SIDE x SIDE axes on a fixed lattice. Returns a 1D array for one row, else 2D.
    pad adds space below the last row for long rotated tick labels."""
    width = LEFT + RIGHT + ncols * SIDE + (ncols - 1) * WSP
    leg = (LEGEND_ROW * legend_rows + 0.04) if legend_rows else 0.0
    head = TITLE_ROW if title else 0.0
    height = head + TOP + nrows * SIDE + (nrows - 1) * HSP + BOTTOM + pad + leg
    fig = plt.figure(figsize=(width, height))
    axes = np.empty((nrows, ncols), dtype=object)
    for r in range(nrows):
        for c in range(ncols):
            x0 = (LEFT + c * (SIDE + WSP)) / width
            y0 = (leg + pad + BOTTOM + (nrows - 1 - r) * (SIDE + HSP)) / height
            axes[r, c] = fig.add_axes([x0, y0, SIDE / width, SIDE / height])
    if title:
        fig.text(0.5, 1.0 - 0.5 * TITLE_ROW / height, title, ha="center", va="center",
                 fontsize=9)
    return fig, (axes[0] if nrows == 1 else axes)


def panel_title(ax, letter, name):
    ax.set_title("(%s) %s" % (letter, name), pad=3)


def frame(ax, letter, title, xlabel, ylabel, xticks=None, axis="both"):
    panel_title(ax, letter, title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25, ls=":", axis=axis)
    if ax.get_yscale() == "linear":
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    if xticks is not None:
        ax.set_xticks(list(xticks))


def handles(labels, names=None):
    names = names or labels
    return [Line2D([], [], lw=LW, label=n, **STYLE[l]) for l, n in zip(labels, names)]


def swatches(labels, names=None):
    names = names or labels
    return [Patch(color=STYLE[l]["color"], label=n) for l, n in zip(labels, names)]


def inset_legend(ax, hs=None, loc="best", ncol=1):
    kw = dict(loc=loc, ncol=ncol, fontsize=6.5, frameon=False, handlelength=1.4,
              borderaxespad=0.3, labelspacing=0.3)
    if hs is None:
        ax.legend(**kw)
    else:
        ax.legend(handles=hs, **kw)


def finish(fig, out, hs=None, ncol=4):
    if hs:
        fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=ncol,
                   frameon=False, borderaxespad=0.0)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("wrote %s" % out, flush=True)


# ------------------------------------------------------------------ drawing

def series(ax, label, xs, vals, dx=0.0, floor=False):
    """Mean and sample standard deviation of vals[i] at xs[i]."""
    pts = [(x + dx,) + mean_sd(v) for x, v in zip(xs, vals)]
    pts = [p for p in pts if np.isfinite(p[1])]
    if not pts:
        return
    x, mu, sd = (np.asarray(v) for v in zip(*pts))
    lower = np.minimum(sd, 0.9 * mu) if floor else sd
    ax.errorbar(x, mu, yerr=[lower, sd], lw=LW, capsize=CAP, **STYLE[label])


def bar(ax, x, vals, width, color, points=True):
    vals = [v for v in vals if np.isfinite(v)]
    if not vals:
        return
    mu, sd = mean_sd(vals)
    ax.bar(x, mu, width, yerr=sd, color=color, capsize=CAP)
    if points:
        ax.scatter([x] * len(vals), vals, s=3, c="black", zorder=4)


def point(ax, label, xs, ys):
    mx, sx = mean_sd(xs)
    my, sy = mean_sd(ys)
    if np.isfinite(mx) and np.isfinite(my):
        ax.errorbar(mx, my, xerr=sx or None, yerr=sy or None, capsize=CAP,
                    **sty(label, ls="none", ms=5))


def reference(ax, label, value, x0=None, x1=None):
    """Horizontal line at value in the style of label, across the panel or from x0 to x1."""
    if not np.isfinite(value):
        return
    st = STYLE[label]
    if x0 is None:
        ax.axhline(value, color=st["color"], ls=st["ls"], lw=1.0, zorder=1)
    else:
        ax.hlines(value, x0, x1, colors=st["color"], linestyles=st["ls"], lw=1.2, zorder=5)


def support_panel(ax, H, gap, tau, color):
    """Valid set in pale green, density support H >= tau in color, cropped to a square."""
    _, _, V, _, _ = build_grid(gap)
    lo, hi, bins = grid_bounds(gap)
    extent = (lo, hi, lo, hi)
    ax.imshow(V.T, extent=extent, origin="lower",
              cmap=ListedColormap(["white", "#EAF3EC"]), vmin=0, vmax=1, aspect="auto")
    sup = np.ma.masked_where(H < tau, np.ones_like(H))
    ax.imshow(sup.T, extent=extent, origin="lower", cmap=ListedColormap([color]),
              vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    # V and H are indexed [x, y]; the images above are drawn transposed.
    xi, yi = np.where((V > 0) | (H >= tau))
    xmin, xmax, ymin, ymax = lo, hi, lo, hi
    if len(xi):
        d = (hi - lo) / bins
        x0, x1 = lo + xi.min() * d, lo + (xi.max() + 1) * d
        y0, y1 = lo + yi.min() * d, lo + (yi.max() + 1) * d
        px = max(0.04 * (x1 - x0), 0.02 * (hi - lo))
        py = max(0.04 * (y1 - y0), 0.02 * (hi - lo))
        xmin, xmax = max(lo, x0 - px), min(hi, x1 + px)
        ymin, ymax = max(lo, y0 - py), min(hi, y1 + py)
    half = 0.5 * max(xmax - xmin, ymax - ymin)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_xticks([])
    ax.set_yticks([])


# --------------------------------------------------------------- statistics

def mean_sd(v):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    if not len(v):
        return (np.nan, np.nan)
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0)


def welch(a, b):
    a = [x for x in a if np.isfinite(x)]
    b = [x for x in b if np.isfinite(x)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    return float(np.mean(a) - np.mean(b)), float(ttest_ind(a, b, equal_var=False).pvalue)


def fmt(v):
    return "%6.1f+-%5.1f" % mean_sd(v)


STAT_KEYS = ("cov", "island", "main", "val", "hits", "first")


def log_stats(tag, label, x, s):
    cols = "  ".join("%s %s" % (k, fmt(s[k])) for k in STAT_KEYS if k in s)
    print("%-10s %-34s %-8s runs %d  %s" % (tag, label, x, s["n"], cols), flush=True)


def log_welch(tag, a, b):
    diff, p = welch(a, b)
    print("welch      %-52s %+8.2f  p %.4f" % (tag, diff, p), flush=True)


# ------------------------------------------------------------ run discovery

def load_args(d):
    return yaml.safe_load((Path(d) / "args.yaml").read_text())


def last_iter(d):
    return int(load_args(d).get("num_iters", 500))


def run_dirs(pattern):
    """Finished runs under EXP matching pattern. Checkpoints are not required: every metric
    the tables read is served from the histogram cache when it is present."""
    return [d for d in sorted(EXP.glob(pattern))
            if (d / "args.yaml").exists() and finished(d)]


def first_dirs(patterns):
    for p in patterns:
        ds = run_dirs(p)
        if ds:
            return ds
    return []


def runs(paradigm, arm=None, gap=2.0):
    """Finished runs named <paradigm>_<arm>_gap<g>_s<seed>. The paradigm's own method has no arm."""
    sub = "strait" if paradigm.startswith(("flow", "af")) else "drift"
    name = paradigm if arm is None else "%s_%s" % (paradigm, arm)
    return run_dirs("%s/%s_gap%.1f_s*" % (sub, name, gap))


def pre_dirs(paradigm="drift"):
    return run_dirs("drift/pre_%s_s*" % paradigm)


def last_logged(d, key):
    p = Path(d) / "log.txt"
    if not p.exists():
        return None
    val = None
    pat = re.compile(r"%s: ([-0-9.eE]+)" % re.escape(key))
    for line in p.read_text().splitlines():
        m = pat.search(line)
        if m:
            val = float(m.group(1))
    return val


# ------------------------------------------------- 2D sampling cache, metrics

def cache_path(d, ckpt, alpha, n, gap, nfe=None):
    if nfe == 100:
        nfe = None
    key = "%s|%s|%s|%s|%s|%s" % (Path(d).name, ckpt, alpha, n, gap, nfe)
    h = hashlib.md5(key.encode()).hexdigest()[:16]
    return HCACHE / ("%s_%s.npz" % (Path(d).name, h))


def checkpoint_time(d, ckpt):
    ck = Path(d) / "checkpoints" / ckpt
    return ck.stat().st_mtime if ck.exists() else None


def histogram(d, ckpt, alpha=1.0, n=NPTS, gap=None, nfe=None, kind=None):
    """Sample once, cache the 2D histogram and the fraction of samples on the valid set.
    nfe None samples a flow run at the number of steps it was trained with."""
    d = Path(d)
    args = load_args(d)
    if gap is None:
        gap = float(args.get("strait_gap", args.get("gap", 0.0)) or 0.0)

    p = cache_path(d, ckpt, alpha, n, gap, nfe)
    stamp = checkpoint_time(d, ckpt)
    if p.exists():
        z = np.load(p)
        old = float(z["mtime"]) if "mtime" in z.files else None
        if stamp is None or old is None or abs(old - stamp) < 1.0:
            return z["H"], float(z["sval"]), float(gap)

    kind = kind or run_kind(args)
    if kind == "actflow":
        pts = sample_actflow(d, dict(args), n, ckpt, nfe=nfe)
    elif kind == "density":
        pts = sample_density(d, args, n, ckpt)
    else:
        pts = sample_drift(d, args, n, ckpt, "model", alpha)
    pts = pts[np.isfinite(pts).all(axis=1)]

    _, _, V, _, _ = build_grid(gap)
    lo, hi, bins = grid_bounds(gap)
    H, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=bins, density=True,
                             range=[[lo, hi], [lo, hi]])
    span = hi - lo
    inside = (pts >= lo).all(axis=1) & (pts <= hi).all(axis=1)
    ix = np.clip(((pts[:, 0] - lo) / span * bins).astype(np.int64), 0, bins - 1)
    iy = np.clip(((pts[:, 1] - lo) / span * bins).astype(np.int64), 0, bins - 1)
    sval = float(np.where(inside, V[ix, iy], False).sum()) / max(len(pts), 1)

    HCACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, H=H, sval=sval, mtime=-1.0 if stamp is None else stamp)
    return H, sval, float(gap)


def metrics(d, ckpt, tau, alpha=1.0, n=NPTS, gap=None, nfe=None, kind=None):
    H, sval, gap = histogram(d, ckpt, alpha, n, gap, nfe, kind)
    _, _, V, island, main = build_grid(gap)
    sup = H >= tau
    return {
        "cov": float((sup & V).sum() / max(V.sum(), 1)),
        "val": float((sup & V).sum() / max(sup.sum(), 1)),
        "main": float((sup & main).sum() / max(main.sum(), 1)),
        "island": float((sup & island).sum() / max(island.sum(), 1)),
        "sample_val": sval,
    }


def group_stats(dirs, gap, tau=TAU, alpha=1.0, n=NPTS, nfe=None, kind=None):
    """Per-run percentages at the last checkpoint, plus hits and first-hit index from the logs."""
    if not dirs:
        return None
    ms = [metrics(d, "last.pt", tau, alpha, n, gap=gap, nfe=nfe, kind=kind) for d in dirs]
    st = [run_stats(d) for d in dirs]
    first = [s.get("first", np.nan) for s in st]
    return {
        "n": len(dirs),
        "cov": [100 * m["cov"] for m in ms],
        "main": [100 * m["main"] for m in ms],
        "island": [100 * m["island"] for m in ms],
        "val": [100 * m["sample_val"] for m in ms],
        "hits": [s.get("hits", np.nan) for s in st],
        "first": [f for f in first if np.isfinite(f) and f >= 0],
    }


def alpha_sweep(dirs, gap, tau=TAU, n=NPTS, alphas=ALPHAS):
    """Mean percentages over runs for each alpha, the frontier traced by the drift scale."""
    out = {k: [] for k in ("cov", "main", "island", "val")}
    for al in alphas:
        ms = [metrics(d, "last.pt", tau, al, n, gap=gap) for d in dirs]
        out["cov"].append(100 * np.mean([m["cov"] for m in ms]))
        out["main"].append(100 * np.mean([m["main"] for m in ms]))
        out["island"].append(100 * np.mean([m["island"] for m in ms]))
        out["val"].append(100 * np.mean([m["sample_val"] for m in ms]))
    return out


class Arm:
    """A run family scored at one alpha and one number of sampling steps.

    Runs are <paradigm>_<token>_gap<g>_s<seed>, or match pattern with {g} for the gap. nfe None
    samples a flow run at the steps it was trained with, so Arm("ActFlow, 1 step", "af", "w100",
    nfe=1) is the released ActFlow sampled in one step."""

    def __init__(self, label, paradigm=None, token=None, alpha=1.0, nfe=None, kind=None,
                 pattern=None):
        self.label = label
        self.paradigm = paradigm
        self.token = token
        self.alpha = float(alpha)
        self.nfe = nfe
        self.kind = kind
        self.pattern = pattern

    def dirs(self, gap):
        if self.pattern is not None:
            return run_dirs(self.pattern.format(g="%.1f" % gap))
        return runs(self.paradigm, self.token, gap)

    def stats(self, gap, tau=TAU, n=NPTS):
        return group_stats(self.dirs(gap), gap, tau, self.alpha, n, self.nfe, self.kind)

    def metrics(self, gap, tau=TAU, n=NPTS):
        return [metrics(d, "last.pt", tau, self.alpha, n, gap=gap, nfe=self.nfe, kind=self.kind)
                for d in self.dirs(gap)]

    def trains(self):
        """True when the arm's own training run produced its logs, so hits and first hit apply."""
        return self.nfe is None and self.alpha == 1.0


# ------------------------------------------------------- reach diagnostics

def island_box(gap):
    X, Y, _, island, _ = build_grid(gap)
    lo, hi, bins = grid_bounds(gap)
    half = 0.5 * (hi - lo) / bins
    xs, ys = X[island], Y[island]
    return xs.min() - half, xs.max() + half, ys.min() - half, ys.max() + half


def island_queries(d, gap=2.0):
    """Accepted queries landing in the disconnected component, cached next to the histograms."""
    d = Path(d)
    stamp = checkpoint_time(d, "last.pt")
    p = HCACHE / ("%s_iq_%s.json" % (d.name, gap))
    if p.exists():
        z = json.loads(p.read_text())
        if stamp is None or "mtime" not in z or abs(z["mtime"] - stamp) < 1.0:
            return z["n"]
    if stamp is None:
        return np.nan
    P = torch.load(d / "checkpoints" / "last.pt", map_location="cpu")["D_pos"]
    if len(P) == 0:
        n = 0
    else:
        x, y = P[:, 0] + 0.5, P[:, 1]
        n = int(((x >= -1) & (x <= 1) & (y >= 2 + gap) & (y <= 3 + gap)).sum())
    HCACHE.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"n": n, "mtime": stamp}))
    return n


def seed_bound(d, gap=2.0, n=1_000_000):
    """Expected number of probes whose seed lies within the travel of the island, over all rounds."""
    d = Path(d)
    args = load_args(d)
    s = build_domain(args, torch.device("cpu")).scale
    sh = args.get("probe_seed_h")
    sigma = s * (sh if sh is not None and sh >= 0 else args["probe_h_max"])
    travel = s * args["probe_steps"] * args["probe_step"]
    x0, x1, y0, y1 = island_box(gap)
    rng = np.random.default_rng(0)
    total = 0.0
    for c in CKPTS:
        ck = d / "checkpoints" / ("ckpt_%d.pt" % c)
        if not ck.exists():
            return float("nan")
        pts = sample_drift(d, args, n, ck.name, "model", 1.0)
        lo, hi, _ = grid_bounds(gap)
        pts = np.clip(pts + sigma * rng.standard_normal(pts.shape), lo, hi)
        dx = np.maximum(np.maximum(x0 - pts[:, 0], pts[:, 0] - x1), 0.0)
        dy = np.maximum(np.maximum(y0 - pts[:, 1], pts[:, 1] - y1), 0.0)
        total += float(np.mean(np.hypot(dx, dy) <= travel)) * args["ckpt_every"]
    return args["samples_per_iter"] * total