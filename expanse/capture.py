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
import torch.nn.functional as F
import yaml

from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from expanse.core import CELL, auto_lengthscale, build_domain, build_grid, grid_bounds
from expanse.core import DriftGenerator, VerifierPosterior

ROOT = Path(__file__).resolve().parent.parent
EXP = Path(os.environ.get("EXPANSE_EXP", ROOT / "experiments")).resolve()
LOGS = Path(os.environ.get("EXPANSE_LOGS", ROOT / "logs")).resolve()
FIGS = Path(os.environ.get("EXPANSE_FIG", ROOT / "figures")).resolve()
MARGIN = 1.5 * CELL

ITER = re.compile(r"\(iter=(\d+)\) (.*)")
PAIR = re.compile(r"([A-Za-z_0-9@.]+): (-?[0-9.]+(?:e[-+]?[0-9]+)?|nan)")

FIELDS = ["run", "gap", "seed", "ckpt", "iter", "rho", "sigma0", "beta", "B",
          "p_exact", "p_exact_se", "p_seed_in_C", "upper_thm34",
          "lower_field", "lower_traj", "best_angle", "best_c",
          "violations", "hits_certified_frac",
          "align_hit_q10", "align_hit_q50", "align_hit_q90",
          "round_lb_field", "round_exact", "round_ub",
          "pred_hits_per_round", "obs_hits_per_round"]


def emit(msg):
    print(msg, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / "capture.txt", "a") as f:
        f.write(msg + "\n")


def load_state(d, ckpt, dev):
    args = yaml.safe_load(open(d / "args.yaml"))
    if args.get("probe_mode", "occupancy") != "occupancy":
        raise ValueError("capture analysis needs probe_mode=occupancy")
    if float(args.get("probe_noise", 0.0)) > 0:
        raise ValueError("capture analysis needs probe_noise=0 (deterministic flow)")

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
            in_dim=dom.dim, n_features=args["rff_features"], lengthscale=ell,
            noise=args["gp_noise"], levels=levels, device=dev, seed=args["seed"],
        )
        unc.load(blob["unc"])

    seed_h = args.get("probe_seed_h", -1.0)
    if seed_h is None or seed_h < 0:
        seed_h = args["probe_h_max"]
    cfg = {
        "steps": int(args["probe_steps"]),
        "step": sc * float(args["probe_step"]),
        "beta": float(args["probe_beta"]),
        "h_max": sc * float(args["probe_h_max"]),
        "h_min": sc * float(args["probe_h_min"]),
        "seed_h": sc * float(seed_h),
        "anchor_n": int(args.get("anchor_n", 512)),
        "B": int(args["samples_per_iter"]),
        "num_iters": int(args["num_iters"]),
        "gap": float(args.get("gap", 0.0)),
        "seed": int(args.get("seed", -1)),
    }
    cfg["rho"] = cfg["steps"] * cfg["step"]
    return dom, gen, unc, cfg


def schedule(cfg):
    lo = math.log(max(cfg["h_min"], 1e-6))
    hi = math.log(max(cfg["h_max"], 1e-6))
    K = cfg["steps"]
    return [math.exp(hi + (lo - hi) * (k / max(K - 1, 1))) for k in range(K)]


def unit_direction(x, h, unc, anchor, beta, chunk=8192):
    use_acq = unc is not None and unc.n_obs > 0
    li, s = None, None
    if use_acq:
        li = unc.level_index(h)
        with torch.no_grad():
            s = unc.variance(anchor, li).mean().clamp_min(1e-12)
    out = []
    for a in range(0, len(x), chunk):
        xb = x[a:a + chunk]
        v_plus = None
        if beta > 0:
            with torch.no_grad():
                d2 = torch.cdist(xb, anchor) ** 2
                w = torch.softmax(-d2 / (2.0 * h * h), dim=1)
                v_plus = w @ anchor - xb
        if use_acq:
            g = unc.variance_grad(xb, li) / s
            d = g if v_plus is None else v_plus + (h * h / beta) * g
        else:
            d = v_plus
        if d is None:
            d = torch.zeros_like(xb)
        out.append(d / d.norm(dim=-1, keepdim=True).clamp_min(1e-8))
    return torch.cat(out, 0)


def flow(x0, cfg, unc, anchor, project):
    x = x0.clone()
    units = []
    for h in schedule(cfg):
        u = unit_direction(x, h, unc, anchor, cfg["beta"])
        x = project(x + cfg["step"] * u)
        units.append(u)
    if not units:
        return x, torch.zeros(len(x0), 0, x0.shape[1], device=x0.device)
    return x, torch.stack(units, 1)


def grid_field(grid, cfg, unc, anchor):
    if cfg["steps"] <= 0:
        return torch.zeros(0, len(grid), grid.shape[1], device=grid.device)
    cache, out = {}, []
    use_acq = unc is not None and unc.n_obs > 0
    for k, h in enumerate(schedule(cfg)):
        key = unc.level_index(h) if (cfg["beta"] <= 0 and use_acq) else ("k", k)
        if key not in cache:
            cache[key] = unit_direction(grid, h, unc, anchor, cfg["beta"])
        out.append(cache[key])
    return torch.stack(out, 0)


def structures(rho, c, e, dev):
    R = int(math.ceil((rho + MARGIN) / CELL))
    o = torch.arange(-R, R + 1, dtype=torch.float32, device=dev) * CELL
    VX, VY = torch.meshgrid(o, o, indexing="ij")
    nrm = (VX ** 2 + VY ** 2).sqrt()
    proj = VX * e[0] + VY * e[1]
    ball = nrm <= rho + MARGIN
    cap = ball & (proj >= c * rho - MARGIN)
    cone = ball & (proj >= c * nrm - MARGIN)
    return cap, cone, R


def erode(mask, ker, R):
    out = F.conv2d(mask[None, None].float(), ker[None, None].float(), padding=R)[0, 0]
    return out >= ker.sum() - 0.5


def component_distance(x, gap):
    a1, a2, b1, b2 = -1.5, 0.5, 2.0 + gap, 3.0 + gap
    dx = torch.clamp(a1 - x[:, 0], min=0) + torch.clamp(x[:, 0] - a2, min=0)
    dy = torch.clamp(b1 - x[:, 1], min=0) + torch.clamp(x[:, 1] - b2, min=0)
    return (dx ** 2 + dy ** 2).sqrt()


def cell_index(x, dom):
    span = dom.hi - dom.lo
    ix = ((x[:, 0] - dom.lo) / span * dom.bins).long().clamp(0, dom.bins - 1)
    iy = ((x[:, 1] - dom.lo) / span * dom.bins).long().clamp(0, dom.bins - 1)
    return ix, iy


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


def quantiles(v):
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    q = torch.quantile(v.float().cpu(), torch.tensor([0.1, 0.5, 0.9]))
    return float(q[0]), float(q[1]), float(q[2])


@torch.no_grad()
def draw_seeds(gen, cfg, dom, n, dev):
    x_gen = gen.sample(n, alpha=1.0, device=dev)
    x0 = dom.project(x_gen + cfg["seed_h"] * torch.randn_like(x_gen))
    anchor = gen.sample(cfg["anchor_n"], alpha=1.0, device=dev)
    return x0, anchor


def analyze(d, ckpt, n, angles, cs, window, dev):
    dom, gen, unc, cfg = load_state(d, ckpt, dev)
    rho, gap, B = cfg["rho"], cfg["gap"], cfg["B"]
    torch.manual_seed(0)

    x0, anchor = draw_seeds(gen, cfg, dom, n, dev)
    end, units = flow(x0, cfg, unc, anchor, dom.project)
    hit = dom.in_component(end)
    seed_in = dom.in_component(x0)
    upper = component_distance(x0, gap) <= rho
    ix, iy = cell_index(x0, dom)

    grid = torch.tensor(np.stack([dom.X.ravel(), dom.Y.ravel()], -1),
                        dtype=torch.float32, device=dev)
    U = grid_field(grid, cfg, unc, anchor)
    end_grid, _ = flow(grid, cfg, unc, anchor, dom.project)
    basin = dom.in_component(end_grid).reshape(dom.bins, dom.bins)
    Cmask = torch.tensor(dom.island, device=dev)

    S_union = torch.zeros_like(Cmask)
    traj_cert = torch.zeros(n, dtype=torch.bool, device=dev)
    best = (0.0, float("nan"), float("nan"))
    for ang in angles:
        e = torch.tensor([math.cos(math.radians(ang)), math.sin(math.radians(ang))],
                         dtype=torch.float32, device=dev)
        if U.shape[0] == 0:
            break
        a_field = (U @ e).min(dim=0).values.reshape(dom.bins, dom.bins)
        a_traj = (units @ e).min(dim=1).values
        for c in cs:
            cap, cone, R = structures(rho, c, e, dev)
            S_cap = erode(Cmask, cap, R)
            if not bool(S_cap.any()):
                continue
            S = S_cap & erode(a_field >= c, cone, R)
            S_union |= S
            traj_cert |= (a_traj >= c) & S_cap[ix, iy]
            mass = float(S[ix, iy].float().mean())
            if mass > best[0]:
                best = (mass, ang, c)

    field_cert = S_union[ix, iy]
    p_exact = float(hit.float().mean())
    p_se = math.sqrt(max(p_exact * (1 - p_exact), 0.0) / n)
    lower_field = float(field_cert.float().mean())
    lower_traj = float(traj_cert.float().mean())
    ub = float(upper.float().mean())
    violations = int((field_cert & ~hit).sum())
    n_hit = int(hit.sum())
    cert_frac = float((field_cert & hit).sum()) / max(n_hit, 1)

    e_gap = torch.tensor([0.0, 1.0], device=dev)
    moved = hit & ~seed_in
    if units.shape[1] > 0:
        q10, q50, q90 = quantiles((units[moved] @ e_gap).min(dim=1).values)
    else:
        q10 = q50 = q90 = float("nan")

    it = ckpt_iter(ckpt, cfg["num_iters"])
    obs = observed_rate(hits_by_iter(d / "log.txt"), it, window)

    fig, ax = plt.subplots(figsize=(4.2, 4.2), constrained_layout=True)
    ext = (dom.lo, dom.hi, dom.lo, dom.hi)
    ax.contourf(dom.X, dom.Y, dom.V.astype(float), levels=[0.5, 1.5], colors=["#d9efd9"])
    ax.contourf(dom.X, dom.Y, basin.cpu().numpy().astype(float), levels=[0.5, 1.5],
                colors=["#4c78a8"], alpha=0.45)
    ax.contourf(dom.X, dom.Y, S_union.cpu().numpy().astype(float), levels=[0.5, 1.5],
                colors=["#e45756"], alpha=0.8)
    dist = component_distance(grid, gap).reshape(dom.bins, dom.bins).cpu().numpy()
    ax.contour(dom.X, dom.Y, dist, levels=[rho], colors="black", linestyles="--", linewidths=0.8)
    H, _, _ = np.histogram2d(x0[:, 0].cpu().numpy(), x0[:, 1].cpu().numpy(),
                             bins=dom.bins, density=True,
                             range=[[dom.lo, dom.hi], [dom.lo, dom.hi]])
    ax.contour(dom.X, dom.Y, H, levels=[0.01, 0.05], colors="gray", linewidths=0.6)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_title(f"{d.name} {ckpt}\nblue: exact basin, red: certified S, dashed: B(C, rho)",
                 fontsize=7)
    out = LOGS / "capture"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{d.name}_{ckpt.replace('.pt', '')}.png", dpi=160)
    plt.close(fig)
    np.savez(out / f"{d.name}_{ckpt.replace('.pt', '')}.npz",
             basin=basin.cpu().numpy(), S=S_union.cpu().numpy(), seed_density=H)

    if units.shape[1] > 0 and int(moved.sum()) > 0:
        al = (units[moved] @ e_gap).float().cpu()
        qs = torch.quantile(al, torch.tensor([0.1, 0.5, 0.9]), dim=0)
        net = quantiles(((end - x0)[moved] @ e_gap) / max(rho, 1e-8))
        table = np.column_stack([
            np.arange(al.shape[1]), np.array(schedule(cfg)),
            qs.T.numpy(), al.mean(0).numpy(), (al > 0).float().mean(0).numpy(),
        ])
        np.savetxt(out / f"{d.name}_{ckpt.replace('.pt', '')}_profile.csv", table,
                   delimiter=",", comments="",
                   header="step,h,align_q10,align_q50,align_q90,align_mean,frac_positive")
        emit(f"    profile {d.name} {ckpt}: n_hit {int(moved.sum())}, "
             f"net advance / rho q10 {net[0]:.3f} q50 {net[1]:.3f} q90 {net[2]:.3f}, "
             f"mean alignment over steps {float(al.mean()):.3f}")
        
    return {
        "run": d.name, "gap": gap, "seed": cfg["seed"], "ckpt": ckpt, "iter": it,
        "rho": rho, "sigma0": cfg["seed_h"], "beta": cfg["beta"], "B": B,
        "p_exact": p_exact, "p_exact_se": p_se,
        "p_seed_in_C": float(seed_in.float().mean()), "upper_thm34": ub,
        "lower_field": lower_field, "lower_traj": lower_traj,
        "best_angle": best[1], "best_c": best[2],
        "violations": violations, "hits_certified_frac": cert_frac,
        "align_hit_q10": q10, "align_hit_q50": q50, "align_hit_q90": q90,
        "round_lb_field": 1.0 - (1.0 - lower_field) ** B,
        "round_exact": 1.0 - (1.0 - p_exact) ** B,
        "round_ub": min(1.0, B * ub),
        "pred_hits_per_round": B * p_exact, "obs_hits_per_round": obs,
    }

PLOT_RC = {"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
           "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6,
           "axes.linewidth": 0.7}
C_EXACT, C_BOUND, C_LOWER, C_LIGHT = "red", "black", "dimgray", "pink"
SERIES_STYLE = {
    "exact": dict(color=C_EXACT, ls="-", marker="s", ms=3),
    "bound": dict(color=C_BOUND, ls="--", marker="o", ms=3),
    "lower": dict(color=C_LOWER, ls=":", marker="x", ms=3),
}
SERIES_LABEL = {
    "exact": r"Capture probability $\nu_t(C)$",
    "bound": r"Upper bound $\mu^{seed}(C\oplus B_\rho)$ (Thm. 3.4)",
    "lower": r"Lower bound $\mu^{seed}(C\ominus B_\rho)$",
}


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
    series = {
        "bound": lambda r: r["upper_thm34"],
        "lower": lambda r: r["p_seed_in_C"] if r["rho"] <= 0 else 0.0,
        "exact": lambda r: r["p_exact"],
    }
    for key, fn in series.items():
        pts = [mean_std([fn(r) for r in groups[x]]) for x in xs]
        mu = np.array([p[0] for p in pts])
        sd = np.array([p[1] for p in pts])
        ax.errorbar(xs, mu, yerr=[np.minimum(sd, 0.9 * mu), sd], lw=1.3,
                    capsize=1.5, **SERIES_STYLE[key])
        emit(f"plot {name} {key}: " + ", ".join(
            f"{x:g}: {p[0]:.5f}+-{p[1]:.5f}" for x, p in zip(xs, pts)))
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_ylim(bottom=0)


def plot_map(ax, rows, run, ckpt, gap):
    ax.set_xticks([])
    ax.set_yticks([])
    npz = LOGS / "capture" / f"{run}_{ckpt}.npz"
    row = next((r for r in rows if r["run"] == run and r["ckpt"] == ckpt + ".pt"), None)
    if not npz.exists() or row is None:
        emit(f"plot map: missing {npz} or its row in capture.csv")
        return
    z = np.load(npz)
    rho = row["rho"]
    X, Y, V, _, _ = build_grid(gap)
    lo, hi, _ = grid_bounds(gap)
    a1, a2, b1, b2 = -1.5, 0.5, 2.0 + gap, 3.0 + gap
    dx = np.maximum(np.maximum(a1 - X, X - a2), 0.0)
    dy = np.maximum(np.maximum(b1 - Y, Y - b2), 0.0)
    ext = (lo, hi, lo, hi)
    ax.imshow(V.T, extent=ext, origin="lower", vmin=0, vmax=1, aspect="auto",
              cmap=ListedColormap(["white", "#EAF3EC"]))
    basin = np.ma.masked_where(~z["basin"], np.ones(z["basin"].shape))
    ax.imshow(basin.T, extent=ext, origin="lower", vmin=0, vmax=1, aspect="auto",
              cmap=ListedColormap([C_EXACT]), interpolation="nearest")
    ax.contour(X, Y, np.hypot(dx, dy), levels=[rho], colors=C_BOUND,
               linestyles="--", linewidths=0.8)
    ax.contour(X, Y, blur(z["seed_density"]), levels=[0.01, 0.05], colors=C_LOWER,
               linewidths=0.6)

    x0 = max(lo, min(X[V].min(), a1 - rho))
    x1 = min(hi, max(X[V].max(), a2 + rho))
    y0 = max(lo, min(Y[V].min(), b1 - rho))
    y1 = min(hi, max(Y[V].max(), b2 + rho))
    half = 0.5 * max(x1 - x0, y1 - y0) + 0.15
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.legend(handles=[Line2D([], [], color=C_LOWER, lw=0.6, label="Seed density")],
              frameon=False, loc="lower left", fontsize=5.5, handlelength=1.0)


def plot_totals(ax, rows, prefix):
    runs = {}
    for r in rows:
        if r["run"].startswith(prefix):
            runs.setdefault(r["run"], []).append(r)
    names = sorted(k for k, v in runs.items() if len(v) >= 2)
    if not names:
        emit(f"plot totals: no runs with two or more checkpoints match {prefix}")
        return
    obs, mass, bound = [], [], []
    for name in names:
        rs = sorted(runs[name], key=lambda r: r["iter"])
        obs.append(logged_hits(name))
        mass.append(round_total(rs, "p_exact"))
        bound.append(round_total(rs, "upper_thm34"))
        emit(f"plot totals {name}: observed {obs[-1]:.0f}, capture mass {mass[-1]:.0f}, "
             f"bound {bound[-1]:.0f}")
    emit(f"plot totals mean: observed {np.nanmean(obs):.0f}, capture mass {np.mean(mass):.0f}, "
         f"bound {np.mean(bound):.0f}")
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
    for key, col in (("bound", "upper_thm34"), ("exact", "p_exact")):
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
        plot_map(ax[0][0], rows, run, ckpt, gap)
        ax[0][0].set_title(rf"(a) Capture set ($\Delta$={gap:g})", pad=3)

        plot_rounds(ax[0][1], rows, prefix)
        label_axes(ax[0][1], "b", rf"Capture probability ($\Delta$={gap:g})", "Iteration",
                   "Per-probe probability")

        plot_totals(ax[0][2], rows, prefix)
        label_axes(ax[0][2], "c", "Queries in component", "Seed", r"Queries in $C$")

        plot_sweep(ax[1][0], rows, lambda n: n.startswith("drift_tr") and "_sh0_" in n,
                   "rho", "travel")
        ax[1][0].axvline(gap, color=C_LOWER, ls=":", lw=0.8)
        ax[1][0].set_xlim(1.4, 2.6)
        label_axes(ax[1][0], "d", "Travel sweep", r"Travel $\rho$ ($\sigma_0$=0)",
                   "Per-probe probability")

        plot_sweep(ax[1][1], rows, lambda n: n.startswith("drift_sh") and "_tr0_" in n,
                   "sigma0", "seed")
        label_axes(ax[1][1], "e", "Seed sweep", r"Seed scale $\sigma_0$ ($\rho$=0)",
                   "Per-probe probability")

        plot_first_hit(ax[1][2])
        label_axes(ax[1][2], "f", "Mass at first hit", r"Capture mass $\lambda$",
                   "Fraction of runs")

        handles = [
            Line2D([], [], lw=1.4, label=r"Capture: $\Phi_t^{-1}(C)$, $\nu_t(C)$",
                   **SERIES_STYLE["exact"]),
            Line2D([], [], lw=1.4, label=r"Upper: $C\oplus B_\rho$ (Thm. 3.4)",
                   **SERIES_STYLE["bound"]),
            Line2D([], [], lw=1.4, label=r"Lower: $C\ominus B_\rho$",
                   **SERIES_STYLE["lower"]),
            Patch(color=C_LOWER, label=r"Observed $N_C$"),
            Patch(color=C_EXACT, label=r"Capture mass $\Lambda_C$"),
            Patch(color=C_LIGHT, label="Thm. 3.4 total"),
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
    p.add_argument("--n", type=int, default=100_000)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--angles", type=str, default="50,60,70,80,90,100,110,120,130")
    p.add_argument("--cs", type=str, default="0.5,0.6,0.7,0.8,0.866,0.9,0.95,0.98")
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
    angles = [float(t) for t in a.angles.split(",")]
    cs = [float(t) for t in a.cs.split(",")]
    LOGS.mkdir(parents=True, exist_ok=True)

    rows = []
    if a.dirs:
        emit(f"{'run':30s} {'ckpt':12s} {'gap':>4s} {'rho':>5s} {'sig0':>5s} "
             f"{'lb_field':>9s} {'lb_traj':>9s} {'p_exact':>9s} {'ub_3.4':>9s} "
             f"{'viol':>5s} {'cert/hit':>8s} {'c_q50':>6s} {'pred':>7s} {'obs':>7s}")
    for d in a.dirs:
        d = Path(d)
        for ck in a.ckpts.split(","):
            if not (d / "checkpoints" / ck).exists():
                continue
            try:
                r = analyze(d, ck, a.n, angles, cs, a.window, dev)
            except Exception as e:
                emit(f"{d.name:30s} {ck:12s} FAILED: {type(e).__name__}: {e}")
                continue
            rows.append(r)
            emit(f"{r['run']:30s} {r['ckpt']:12s} {r['gap']:4.1f} {r['rho']:5.2f} "
                 f"{r['sigma0']:5.2f} {r['lower_field']:9.5f} {r['lower_traj']:9.5f} "
                 f"{r['p_exact']:9.5f} {r['upper_thm34']:9.5f} {r['violations']:5d} "
                 f"{r['hits_certified_frac']:8.3f} {r['align_hit_q50']:6.3f} "
                 f"{r['pred_hits_per_round']:7.3f} {r['obs_hits_per_round']:7.3f}")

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