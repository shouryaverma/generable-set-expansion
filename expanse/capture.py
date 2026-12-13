import argparse
import csv
import math
import os
import re
import subprocess
import sys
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

from expanse.core import (auto_lengthscale, build_domain, build_grid, frontier_probe, grid_bounds,
                          sample_counts, support_density)
from expanse.core import DriftGenerator, VerifierPosterior

ROOT = Path(__file__).resolve().parent.parent
EXP = Path(os.environ.get("EXPANSE_EXP", ROOT / "experiments")).resolve()
LOGS = Path(os.environ.get("EXPANSE_LOGS", ROOT / "logs")).resolve()
FIGS = Path(os.environ.get("EXPANSE_FIG", ROOT / "figures")).resolve()

ITER = re.compile(r"\(iter=(\d+)\) (.*)")
PAIR = re.compile(r"([A-Za-z_0-9@.]+): (-?[0-9.]+(?:e[-+]?[0-9]+)?|nan)")

FIELDS = ["run", "gap", "seed", "ckpt", "iter", "cap", "sigma0", "select", "B",
          "p_exact", "p_exact_se", "p_seed_in_C", "upper_path", "upper_cap", "violations",
          "travel_q50", "travel_q90", "travel_hit_q50", "at_seed",
          "pred_hits_per_round", "obs_hits_per_round"]


def emit(msg):
    print(msg, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / "capture.txt", "a") as f:
        f.write(msg + "\n")


def load_state(d, ckpt, dev):
    args = yaml.safe_load(open(d / "args.yaml"))
    dom = build_domain(args, dev)
    sc = dom.scale
    gen = DriftGenerator(
        noise_dim=args["noise_dim"], out_dim=dom.dim, hidden=args["hidden"],
        depth=args["depth"], steps=args.get("gen_steps", 1),
    ).to(dev)
    blob = torch.load(d / "checkpoints" / ckpt, map_location=dev, weights_only=False)
    gen.load_state_dict(blob["model"])
    gen.eval()

    unc = None
    if not args.get("no_uncertainty", False):
        levels = tuple(sc * float(h) for h in args["levels"].split(","))
        ell = args["lengthscale"] if args["lengthscale"] > 0 else auto_lengthscale(dom)
        unc = VerifierPosterior(
            in_dim=dom.dim, lengthscale=ell, noise=args["gp_noise"], levels=levels, device=dev,
        )
        unc.load(blob["unc"])
    mode = args.get("probe_mode", "occupancy")
    if mode == "knn_novelty" and unc is None:
        raise ValueError("knn_novelty replays its archive from the posterior queries")

    seed_h = args.get("probe_seed_h", -1.0)
    if seed_h is None or seed_h < 0:
        seed_h = args["probe_h_max"]
    cfg = {
        "steps": int(args["probe_steps"]),
        "step": sc * float(args["probe_step"]),
        "noise": float(args.get("probe_noise", 0.0)),
        "beta": float(args["probe_beta"]),
        "h_max": sc * float(args["probe_h_max"]),
        "h_min": sc * float(args["probe_h_min"]),
        "seed_h": sc * float(seed_h),
        "mode": mode,
        "knn": int(args.get("knn", 15)),
        "select": bool(args.get("probe_select", False)),
        "anchor_n": int(args.get("anchor_n", 512)),
        "B": int(args["samples_per_iter"]),
        "num_iters": int(args["num_iters"]),
        "gap": float(args.get("gap", 0.0)),
        "seed": int(args.get("seed", -1)),
    }
    cfg["cap"] = cfg["steps"] * cfg["step"]
    return dom, gen, unc, cfg


def probe_batches(gen, unc, cfg, dom, x0, seed_h, chunk=8192):
    """The training probe on the samples x0, in batches that bound the memory of the posterior
    gradient. The projection the probe applies to its seed and after every step records the
    path, so the probe runs exactly as in training. Returns the queries, the seeds and the path
    length from each seed to its query, taken at the first point on the path equal to the query."""
    with torch.no_grad():
        anchor = gen.sample(cfg["anchor_n"], alpha=1.0, device=x0.device)
    archive = None if unc is None else unc.X
    out = ([], [], [])
    for a in range(0, len(x0), chunk):
        pts = []

        def project(z):
            z = dom.project(z)
            pts.append(z)
            return z

        q = frontier_probe(
            x0[a:a + chunk], anchor, unc, cfg["steps"], cfg["step"], cfg["noise"],
            beta=cfg["beta"], h_max=cfg["h_max"], h_min=cfg["h_min"], seed_h=seed_h,
            project=project, mode=cfg["mode"], archive=archive, knn=cfg["knn"],
            select=cfg["select"],
        )
        P = torch.stack(pts, 0)
        walk = torch.cat([torch.zeros(1, P.shape[1], device=P.device),
                          (P[1:] - P[:-1]).norm(dim=-1).cumsum(0)], 0)
        at = (P == q.unsqueeze(0)).all(-1).float().argmax(0)
        for o, v in zip(out, (q, P[0], walk.gather(0, at.unsqueeze(0))[0])):
            o.append(v)
    return tuple(torch.cat(o, 0) for o in out)


def component_distance(x, gap):
    a1, a2, b1, b2 = -1.5, 0.5, 2.0 + gap, 3.0 + gap
    dx = torch.clamp(a1 - x[:, 0], min=0) + torch.clamp(x[:, 0] - a2, min=0)
    dy = torch.clamp(b1 - x[:, 1], min=0) + torch.clamp(x[:, 1] - b2, min=0)
    return (dx ** 2 + dy ** 2).sqrt()


def hits_by_iter(log):
    out = {}
    if not Path(log).exists():
        return out
    with open(log) as f:
        for line in f:
            m = ITER.search(line)
            if m is None:
                continue
            vals = dict(PAIR.findall(m.group(2)))
            if "hits_C" in vals:
                out[int(m.group(1))] = float(vals["hits_C"])
    return out


def observed_rate(hits, i, window):
    if not hits:
        return float("nan")
    last = max(hits)
    a, b = i, min(i + window, last)
    if b <= a:
        a, b = max(i - window, min(hits)), i
    if a not in hits or b not in hits or b <= a:
        return float("nan")
    return (hits[b] - hits[a]) / (b - a)


def ckpt_iter(ck, num_iters):
    if ck == "last.pt":
        return num_iters - 1
    return int(ck.split("_")[1].split(".")[0])


def analyze(d, ckpt, n, window, dev, basin):
    """Capture probability of one probe of the round after ckpt, with two upper bounds. A query
    in C lies within its path length of its seed, so the seed lies within that length of C (the
    path bound, which holds at any cap). The cap bound replaces the path length by the cap rho.
    violations counts hits outside the path bound and must be 0. With basin, the seeds on the grid
    whose query lands in C and the seed density are saved for the map."""
    dom, gen, unc, cfg = load_state(d, ckpt, dev)
    gap, B = cfg["gap"], cfg["B"]
    torch.manual_seed(0)
    with torch.no_grad():
        x0 = gen.sample(n, alpha=1.0, device=dev)
    query, seed, path = probe_batches(gen, unc, cfg, dom, x0, cfg["seed_h"])
    hit = dom.in_component(query)
    dist = component_distance(seed, gap)
    upper_path = dist <= path
    hit_path = path[hit]
    p_exact = float(hit.float().mean())
    tq = torch.quantile(path, torch.tensor([0.5, 0.9], device=path.device))
    it = ckpt_iter(ckpt, cfg["num_iters"])

    if basin:
        grid = torch.tensor(np.stack([dom.X.ravel(), dom.Y.ravel()], -1),
                            dtype=torch.float32, device=dev)
        end, _, _ = probe_batches(gen, unc, cfg, dom, grid, 0.0)
        counts, m, _ = sample_counts(seed.cpu().numpy(), dom.V, dom.lo, dom.hi, dom.bins)
        out = LOGS / "capture"
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / f"{d.name}_{ckpt.replace('.pt', '')}.npz",
                 basin=dom.in_component(end).reshape(dom.bins, dom.bins).cpu().numpy(),
                 seed_density=support_density(counts, m, dom.lo, dom.hi))

    return {
        "run": d.name, "gap": gap, "seed": cfg["seed"], "ckpt": ckpt, "iter": it,
        "cap": cfg["cap"], "sigma0": cfg["seed_h"], "select": int(cfg["select"]), "B": B,
        "p_exact": p_exact,
        "p_exact_se": math.sqrt(max(p_exact * (1 - p_exact), 0.0) / n),
        "p_seed_in_C": float(dom.in_component(seed).float().mean()),
        "upper_path": float(upper_path.float().mean()),
        "upper_cap": float((dist <= cfg["cap"]).float().mean()),
        "violations": int((hit & ~upper_path).sum()),
        "travel_q50": float(tq[0]), "travel_q90": float(tq[1]),
        "travel_hit_q50": float(hit_path.median()) if len(hit_path) else float("nan"),
        "at_seed": float((path == 0).float().mean()),
        "pred_hits_per_round": B * p_exact,
        "obs_hits_per_round": observed_rate(hits_by_iter(d / "log.txt"), it, window),
    }

PLOT_RC = {"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
           "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6,
           "axes.linewidth": 0.7}
C_EXACT, C_BOUND, C_CAP, C_LOWER, C_LIGHT = "red", "black", "gray", "dimgray", "pink"
SERIES_STYLE = {
    "exact": dict(color=C_EXACT, ls="-", marker="s", ms=3),
    "path": dict(color=C_BOUND, ls="--", marker="o", ms=3),
    "cap": dict(color=C_CAP, ls=":", marker="x", ms=3),
}
SERIES_KEY = {"cap": "upper_cap", "path": "upper_path", "exact": "p_exact"}


REPLAY_SKIP = {"dir", "seed", "verbose", "num_iters", "eval_every", "ckpt_every",
               "capture_samples", "stop_first_hit", "resume_pretrained"}


def replay_args(args):
    from expanse.run import build_parser
    out = []
    for act in build_parser()._actions:
        k = act.dest
        if k in REPLAY_SKIP or not act.option_strings or args.get(k) is None:
            continue
        if isinstance(act, argparse._StoreTrueAction):
            if args[k]:
                out.append(act.option_strings[0])
        else:
            out += [act.option_strings[0], str(args[k])]
    return out


def launch_first_hit(template, seeds, samples, max_iters):
    template = Path(template)
    args = yaml.safe_load(open(template / "args.yaml"))
    base = template.name.rsplit("_s", 1)[0]
    out = LOGS / "first_hit"
    out.mkdir(parents=True, exist_ok=True)
    pre = (template / "checkpoints" / "pretrained.pt").resolve()
    for seed in seeds:
        d = EXP / "drift" / f"fh_{base}_s{seed}"
        if (d / "done").exists():
            emit(f"launch {d.name}: already done")
            continue
        if (d / "log.txt").exists():
            (d / "log.txt").unlink()
        cmd = [sys.executable, "-m", "expanse.run", "--dir", str(d), "--seed", str(seed)]
        cmd += replay_args(args)
        cmd += ["--num_iters", str(min(int(args["num_iters"]), max_iters)),
                "--eval_every", "1000000", "--ckpt_every", "0",
                "--capture_samples", str(samples), "--stop_first_hit"]
        if pre.exists():
            cmd += ["--resume_pretrained", str(pre)]
        emit(f"launch {d.name}")
        with open(out / f"{d.name}.log", "w") as f:
            code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        if code == 0:
            (d / "done").write_text("ok\n")
        else:
            emit(f"launch {d.name}: FAILED with code {code}, see {out / (d.name + '.log')}")


def log_series(log, keys):
    out = {k: {} for k in keys}
    if not Path(log).exists():
        return out
    with open(log) as f:
        for line in f:
            m = ITER.search(line)
            if m is None:
                continue
            vals = dict(PAIR.findall(m.group(2)))
            for k in keys:
                if k in vals:
                    out[k][int(m.group(1))] = float(vals[k])
    return out


def first_hit_masses():
    rows = []
    for d in sorted((EXP / "drift").glob("fh_*")):
        if not (d / "done").exists():
            continue
        s = log_series(d / "log.txt", ("hits_C", "mass_C"))
        its = sorted(set(s["hits_C"]) & set(s["mass_C"]))
        if not its:
            continue
        tau = next((i for i in its if s["hits_C"][i] > 0), None)
        if tau is None:
            before = through = s["mass_C"][its[-1]]
        else:
            earlier = [i for i in its if i < tau]
            before = s["mass_C"][earlier[-1]] if earlier else 0.0
            through = s["mass_C"][tau]
        rows.append({"run": d.name, "round": -1 if tau is None else tau,
                     "before": before, "through": through})
        emit(f"first hit {d.name}: round {rows[-1]['round']}, mass before {before:.4f}, "
             f"through {through:.4f}")
    return rows


def read_rows():
    rows = []
    with open(LOGS / "capture.csv", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({k: (v if k in ("run", "ckpt") else (float(v) if v else float("nan")))
                         for k, v in r.items()})
    return rows


def mean_std(v):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def round_total(rs, key):
    it = np.array([r["iter"] for r in rs])
    y = np.array([r[key] for r in rs])
    return float(rs[0]["B"] * np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(it)))

def capture_totals(run):
    """Capture mass, path bound and cap bound of one run summed over its rounds, from
    capture.csv. All are nan without two analyzed checkpoints."""
    nan = {"mass": float("nan"), "bound": float("nan"), "cap": float("nan")}
    if not (LOGS / "capture.csv").exists():
        return nan
    rs = sorted((r for r in read_rows() if r["run"] == run), key=lambda r: r["iter"])
    if len(rs) < 2:
        return nan
    return {"mass": round_total(rs, "p_exact"), "bound": round_total(rs, "upper_path"),
            "cap": round_total(rs, "upper_cap")}

def logged_hits(run):
    d = next(iter(sorted(EXP.glob(f"*/{run}"))), None)
    if d is None:
        return float("nan")
    hits = hits_by_iter(d / "log.txt")
    return hits[max(hits)] if hits else float("nan")


def axes_grid(nrows, ncols, width=7.2, left=0.60, right=0.10, wsp=0.75, hsp=0.62,
              top=0.30, bottom=0.42, legend=0.36):
    side = (width - left - right - (ncols - 1) * wsp) / ncols
    height = top + nrows * side + (nrows - 1) * hsp + bottom + legend
    fig = plt.figure(figsize=(width, height))
    ax = [[fig.add_axes([(left + c * (side + wsp)) / width,
                         (legend + bottom + (nrows - 1 - r) * (side + hsp)) / height,
                         side / width, side / height]) for c in range(ncols)]
          for r in range(nrows)]
    return fig, ax


def label_axes(ax, ch, title, xlabel=None, ylabel=None):
    ax.set_title(f"({ch}) {title}", pad=3)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25, ls=":")

def blur(H, sigma=1.5):
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    H = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 0, H)
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 1, H)


def plot_sweep(ax, rows, pick, xkey, name):
    groups = {}
    for r in rows:
        if r["ckpt"] == "last.pt" and pick(r["run"]):
            groups.setdefault(round(r[xkey], 4), []).append(r)
    xs = sorted(groups)
    if not xs:
        emit(f"plot {name}: no rows in capture.csv")
        return
    for key, col in SERIES_KEY.items():
        pts = [mean_std([r[col] for r in groups[x]]) for x in xs]
        mu = np.array([p[0] for p in pts])
        sd = np.array([p[1] for p in pts])
        ax.errorbar(xs, mu, yerr=[np.minimum(sd, 0.9 * mu), sd], lw=1.3,
                    capsize=1.5, **SERIES_STYLE[key])
        emit(f"plot {name} {key}: " + ", ".join(
            f"{x:g}: {p[0]:.5f}+-{p[1]:.5f}" for x, p in zip(xs, pts)))
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_ylim(bottom=0)


def plot_map(ax, run, ckpt, gap):
    ax.set_xticks([])
    ax.set_yticks([])
    npz = LOGS / "capture" / f"{run}_{ckpt}.npz"
    if not npz.exists():
        emit(f"plot map: missing {npz}, analyze {run} with --plot_run {run} --plot_ckpt {ckpt}")
        return
    z = np.load(npz)
    X, Y, V, _, _ = build_grid(gap)
    lo, hi, _ = grid_bounds(gap)
    ext = (lo, hi, lo, hi)
    ax.imshow(V.T, extent=ext, origin="lower", vmin=0, vmax=1, aspect="auto",
              cmap=ListedColormap(["white", "#EAF3EC"]))
    basin = np.ma.masked_where(~z["basin"], np.ones(z["basin"].shape))
    ax.imshow(basin.T, extent=ext, origin="lower", vmin=0, vmax=1, aspect="auto",
              cmap=ListedColormap([C_EXACT]), interpolation="nearest")
    ax.contour(X, Y, blur(z["seed_density"]), levels=[0.01, 0.05], colors=C_LOWER,
               linewidths=0.6)
    xv, yv = X[V], Y[V]
    half = 0.5 * max(xv.max() - xv.min(), yv.max() - yv.min()) + 0.3
    cx, cy = 0.5 * (xv.min() + xv.max()), 0.5 * (yv.min() + yv.max())
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.legend(handles=[Line2D([], [], color=C_LOWER, lw=0.6, label="Seed density")],
              frameon=False, loc="lower left", fontsize=5.5, handlelength=1.0)


def plot_totals(ax, rows, prefix):
    names = sorted({r["run"] for r in rows if r["run"].startswith(prefix)})
    tot = {k: capture_totals(k) for k in names}
    names = [k for k in names if np.isfinite(tot[k]["mass"])]
    if not names:
        emit(f"plot totals: no runs with two or more checkpoints match {prefix}")
        return
    obs = [logged_hits(k) for k in names]
    mass = [tot[k]["mass"] for k in names]
    bound = [tot[k]["bound"] for k in names]
    for k, o, m, b in zip(names, obs, mass, bound):
        emit(f"plot totals {k}: observed {o:.0f}, capture mass {m:.0f}, path bound {b:.0f}")
    emit(f"plot totals mean: observed {np.nanmean(obs):.0f}, capture mass {np.mean(mass):.0f}, "
         f"path bound {np.mean(bound):.0f}")
    pos = np.arange(len(names))
    w = 0.27
    ax.bar(pos - w, obs, w, color=C_LOWER)
    ax.bar(pos, mass, w, color=C_EXACT)
    ax.bar(pos + w, bound, w, color=C_LIGHT)
    ax.set_xticks(pos)
    ax.set_xticklabels([str(i) for i in range(len(names))])
    ax.set_yscale("log")
    ax.set_ylim(100, 2 * max(bound))


def plot_rounds(ax, rows, prefix):
    groups = {}
    for r in rows:
        if r["run"].startswith(prefix):
            groups.setdefault(int(r["iter"]), []).append(r)
    its = sorted(k for k, v in groups.items() if len(v) >= 2)
    if len(its) < 2:
        emit(f"plot rounds: fewer than two checkpoints match {prefix}")
        return
    for key, col in SERIES_KEY.items():
        pts = [mean_std([r[col] for r in groups[i]]) for i in its]
        mu = np.array([p[0] for p in pts])
        sd = np.array([p[1] for p in pts])
        ax.errorbar(its, mu, yerr=[np.minimum(sd, 0.9 * mu), sd], lw=1.3, capsize=1.5,
                    **SERIES_STYLE[key])
        emit(f"plot rounds {key}: " + ", ".join(
            f"{i}: {p[0]:.5f}+-{p[1]:.5f}" for i, p in zip(its, pts)))
    ax.set_yscale("log")


def plot_first_hit(ax):
    rows = first_hit_masses()
    if not rows:
        emit("plot first hit: no finished fh_* runs")
        return
    before = np.array([r["before"] for r in rows])
    through = np.array([r["through"] for r in rows])
    n = len(rows)
    lam = np.linspace(0.0, max(5.0, 1.05 * through.max()), 500)
    s_before = np.array([(before >= x).mean() for x in lam])
    s_through = np.array([(through >= x).mean() for x in lam])
    ax.plot(lam, s_through, color=C_LIGHT, lw=1.3, label="Through first hit")
    ax.plot(lam, s_before, color=C_EXACT, lw=1.3, label="Before first hit")
    ax.plot(lam, np.exp(-lam), color=C_BOUND, ls="--", lw=1.0, label=r"$e^{-\lambda}$")
    ax.set_yscale("log")
    ax.set_ylim(0.5 / n, 1.5)
    ax.legend(frameon=False, loc="upper right", fontsize=5.5, handlelength=1.4)
    censored = sum(r["round"] < 0 for r in rows)
    emit(f"plot first hit: {n} runs, {censored} without a hit, mean mass before "
         f"{before.mean():.3f}, through {through.mean():.3f}, max before {before.max():.3f}, "
         f"largest excess over exp(-lambda) {float((s_before - np.exp(-lam)).max()):.3f}")


def plot_panel(run, ckpt, gap):
    rows = read_rows()
    prefix = run.rsplit("_s", 1)[0] + "_s"
    with plt.rc_context(PLOT_RC):
        fig, ax = axes_grid(2, 3)
        plot_map(ax[0][0], run, ckpt, gap)
        ax[0][0].set_title(rf"(a) Capture set ($\Delta$={gap:g})", pad=3)

        plot_rounds(ax[0][1], rows, prefix)
        label_axes(ax[0][1], "b", rf"Capture probability ($\Delta$={gap:g})", "Iteration",
                   "Per-probe probability")

        plot_totals(ax[0][2], rows, prefix)
        label_axes(ax[0][2], "c", "Queries in component", "Seed", r"Queries in $C$")

        plot_sweep(ax[1][0], rows, lambda n: n.startswith("drift_tr") and "_sh0_" in n,
                   "cap", "travel")
        ax[1][0].axvline(gap, color=C_LOWER, ls=":", lw=0.8)
        ax[1][0].set_xlim(0.4, 2.6)
        label_axes(ax[1][0], "d", "Travel sweep", r"Travel cap $\rho$ ($\sigma_0$=0)",
                   "Per-probe probability")

        plot_sweep(ax[1][1], rows, lambda n: n.startswith("drift_sh") and "_tr0_" in n,
                   "sigma0", "seed")
        label_axes(ax[1][1], "e", "Seed sweep", r"Seed scale $\sigma_0$ ($\rho$=0)",
                   "Per-probe probability")

        plot_first_hit(ax[1][2])
        label_axes(ax[1][2], "f", "Mass at first hit", r"Capture mass $\lambda$",
                   "Fraction of runs")

        handles = [
            Line2D([], [], lw=1.4, label=r"Capture $\nu_t(C)$", **SERIES_STYLE["exact"]),
            Line2D([], [], lw=1.4, label=r"Path bound $d(s, C)\leq L$", **SERIES_STYLE["path"]),
            Line2D([], [], lw=1.4, label=r"Cap bound $C\oplus B_\rho$", **SERIES_STYLE["cap"]),
            Patch(color=C_LOWER, label=r"Observed $N_C$"),
            Patch(color=C_EXACT, label=r"Capture mass $\Lambda_C$"),
            Patch(color=C_LIGHT, label="Path bound total"),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3,
                   frameon=False, borderaxespad=0.0, fontsize=7)
        FIGS.mkdir(exist_ok=True)
        out = FIGS / "panel_capture.png"
        fig.savefig(out, dpi=600, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    emit(f"wrote {out}")


def main():
    p = argparse.ArgumentParser(prog="python -m expanse.capture")
    p.add_argument("dirs", nargs="*")
    p.add_argument("--ckpts", type=str,
                   default="ckpt_0.pt,ckpt_100.pt,ckpt_200.pt,ckpt_300.pt,ckpt_400.pt,last.pt")
    p.add_argument("--n", type=int, default=50_000)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--plot", action="store_true")
    p.add_argument("--plot_run", type=str, default="drift_gap2.0_s0")
    p.add_argument("--plot_ckpt", type=str, default="ckpt_0")
    p.add_argument("--plot_gap", type=float, default=2.0)
    p.add_argument("--launch", nargs="*", default=[])
    p.add_argument("--launch_seeds", type=int, default=20)
    p.add_argument("--launch_samples", type=int, default=16384)
    p.add_argument("--launch_max_iters", type=int, default=300)
    a = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGS.mkdir(parents=True, exist_ok=True)

    rows = []
    if a.dirs:
        emit(f"{'run':30s} {'ckpt':12s} {'gap':>4s} {'cap':>5s} {'sig0':>5s} {'sel':>3s} "
             f"{'p_exact':>9s} {'up_path':>9s} {'up_cap':>9s} {'viol':>5s} {'t_q50':>6s} "
             f"{'t_q90':>6s} {'t_hit':>6s} {'seed':>5s} {'pred':>7s} {'obs':>7s}")
    for d in a.dirs:
        d = Path(d)
        for ck in a.ckpts.split(","):
            if not (d / "checkpoints" / ck).exists():
                continue
            try:
                r = analyze(d, ck, a.n, a.window, dev,
                            basin=(d.name == a.plot_run and ck == a.plot_ckpt + ".pt"))
            except Exception as e:
                emit(f"{d.name:30s} {ck:12s} FAILED: {type(e).__name__}: {e}")
                continue
            rows.append(r)
            emit(f"{r['run']:30s} {r['ckpt']:12s} {r['gap']:4.1f} {r['cap']:5.2f} "
                 f"{r['sigma0']:5.2f} {r['select']:3d} {r['p_exact']:9.5f} "
                 f"{r['upper_path']:9.5f} {r['upper_cap']:9.5f} {r['violations']:5d} "
                 f"{r['travel_q50']:6.2f} {r['travel_q90']:6.2f} {r['travel_hit_q50']:6.2f} "
                 f"{r['at_seed']:5.3f} {r['pred_hits_per_round']:7.3f} "
                 f"{r['obs_hits_per_round']:7.3f}")

    if rows:
        path = LOGS / "capture.csv"
        merged = {}
        if path.exists():
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    merged[(r["run"], r["ckpt"])] = r
        for r in rows:
            merged[(r["run"], r["ckpt"])] = r
        with open(path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(merged.values())
        emit(f"wrote {len(rows)} new rows, {len(merged)} total, to {path}")

    for template in a.launch:
        launch_first_hit(template, range(100, 100 + a.launch_seeds), a.launch_samples,
                         a.launch_max_iters)

    if a.plot:
        plot_panel(a.plot_run, a.plot_ckpt, a.plot_gap)

if __name__ == "__main__":
    main()