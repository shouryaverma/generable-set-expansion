import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from expanse.core import build_domain, build_grid, grid_bounds, score
from expanse.core import DriftGenerator

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"

THRESHOLDS = (0.002, 0.005, 0.01, 0.02, 0.05)

ITER = re.compile(r"\(iter=(\d+)\) (.*)")
PAIR = re.compile(r"([A-Za-z_0-9@.]+): (-?[0-9.]+(?:e[-+]?[0-9]+)?|nan)")


# ---------------------------------------------------------------------------
# Sampling and coverage
# ---------------------------------------------------------------------------

def run_kind(args: dict) -> str:
    if "problem_setup" in args:
        return "actflow"
    if "method" in args:
        return "density"
    return "drift"


def run_gap(args: dict) -> float:
    return float(args.get("strait_gap", args.get("gap", 0.0)))


def sample_drift(exp_dir, args, n, ckpt, weights, alpha, dom=None):
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dom is None:
        dom = build_domain(args, dev)
    gen = DriftGenerator(
        noise_dim=args["noise_dim"],
        out_dim=dom.dim,
        hidden=args["hidden"],
        depth=args["depth"],
        steps=args.get("gen_steps", 1),
    ).to(dev)
    blob = torch.load(Path(exp_dir) / "checkpoints" / ckpt, map_location=dev, weights_only=False)
    gen.load_state_dict(blob[weights] if weights in blob else blob["model"])
    gen.eval()
    return gen.sample(n, alpha=alpha, device=dev).cpu().numpy()


def sample_actflow(exp_dir, args, n, ckpt, chunk=8192, nfe=None):
    from diffusiongym import construct_env
    from diffusiongym.rewards import DummyReward

    from adm.setups.toy import ToyProblemSetup

    exp_dir = Path(exp_dir)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = sample_actflow.__dict__.setdefault("cache", {})
    key = repr(sorted((k, repr(v)) for k, v in args.items()
                      if k not in ("seed", "dir", "verbose")))
    if key not in cache:
        cache[key] = ToyProblemSetup(args, device=dev)
    setup = cache[key]
    torch.manual_seed(0)
    setup.base_model.load_state_dict(
        torch.load(exp_dir / "checkpoints" / ckpt, map_location=dev, weights_only=False)
    )
    num_steps = int(nfe) if nfe is not None else int(args.get("num_steps", args.get("steps", 100)))
    env = construct_env(setup.base_model, DummyReward(), num_steps)

    out, left = [], n
    with torch.no_grad():
        while left > 0:
            b = min(chunk, left)
            out.append(env.sample(b, pbar=False).sample.data.cpu().numpy())
            left -= b
    return np.concatenate(out, axis=0)

def sample_density(exp_dir, args, n, ckpt):
    from expanse.baselines import MixtureDensity

    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q = MixtureDensity(args["components"]).to(dev)
    blob = torch.load(Path(exp_dir) / "checkpoints" / ckpt, map_location=dev, weights_only=False)
    q.load_state_dict(blob["model"])
    return q.sample(n).cpu().numpy()

def coverage(exp_dir, n=200_000, ckpt=None, threshs=THRESHOLDS, weights="model",
             alphas=(1.0,), gap=None):
    exp_dir = Path(exp_dir)
    args = yaml.safe_load(open(exp_dir / "args.yaml"))
    if gap is not None:
        args["gap"] = float(gap)
        args["strait_gap"] = float(gap)
    kind = run_kind(args)
    gap = run_gap(args)
    ckpt = ckpt or "last.pt"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    if kind == "drift":
        dom = build_domain(args, dev)
        for a in alphas:
            pts = sample_drift(exp_dir, args, n, ckpt, weights, a, dom=dom)
            for t in threshs:
                out[(a, t)] = dom.metrics(pts, thresh=t)
    else:
        _, _, V, island, connected = build_grid(gap)
        lo, hi, bins = grid_bounds(gap)
        if kind == "density":
            pts = sample_density(exp_dir, args, n, ckpt)
        else:
            pts = sample_actflow(exp_dir, args, n, ckpt)
        for t in threshs:
            out[(1.0, t)] = score(pts, V, island, connected, lo, hi, bins, thresh=t)
    return kind, gap, out


def print_coverage(dirs, n, ckpt, weights, threshs, alphas, gap):
    print(f"{'run':30s}  {'kind':8s}  {'gap':>4s}  {'alpha':>6s}  {'tau':>6s}  "
          f"{'cov':>9s}  {'val':>6s}  {'sval':>6s}  {'main':>6s}  {'island':>6s}")
    for d in dirs:
        try:
            kind, g, res = coverage(d, n=n, ckpt=ckpt, threshs=threshs,
                                    weights=weights, alphas=alphas, gap=gap)
            for (a, t), m in res.items():
                print(f"{Path(d).name:30s}  {kind:8s}  {g:4.1f}  {a:6.3f}  {t:6.3f}  "
                      f"{m['cov']:9.4f}  {m['val']:6.4f}  {m['sample_val']:6.4f}  "
                      f"{m['main']:6.4f}  {m['island']:6.4f}")
        except Exception as e:
            print(f"{Path(d).name:30s}  FAILED: {type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Query logs
# ---------------------------------------------------------------------------

def last_metrics(log):
    last, last_iter = {}, -1
    with open(log) as f:
        for line in f:
            m = ITER.search(line)
            if m is None:
                continue
            last_iter = int(m.group(1))
            for k, v in PAIR.findall(m.group(2)):
                last[k] = float(v)
    return last_iter, last


def run_stats(d):
    it, m = last_metrics(Path(d) / "log.txt")
    a = yaml.safe_load(open(Path(d) / "args.yaml"))
    queries = (it + 1) * (int(a["samples_per_iter"]) + int(a.get("model_samples", 0)))
    return {
        "hits": m.get("hits_C", float("nan")),
        "first": m.get("first_hit", float("nan")),
        "queries": queries,
    }


def finished(d):
    d = Path(d)
    if not (d / "log.txt").exists():
        return False
    it, _ = last_metrics(d / "log.txt")
    a = yaml.safe_load(open(d / "args.yaml"))
    return it >= int(a["num_iters"]) - 1


def mean_std(a):
    a = np.asarray(a, dtype=float)
    n = int(np.isfinite(a).sum())
    sd = float(np.nanstd(a, ddof=1)) if n > 1 else 0.0
    return f"{np.nanmean(a):6.1f}+-{sd:4.1f}"


def table(groups, tau, alpha, n, weights, ckpt, gap):
    print(f"{'group':36s} {'runs':>4s} {'cov':>12s} {'valid':>12s} {'main':>12s} "
          f"{'island':>12s} {'hits_C':>14s} {'found':>6s} {'first_hit':>9s}  island_by_seed")
    for g in groups:
        label, pat = g.rsplit("=", 1)
        dirs = sorted({d for p in pat.split("+") for d in EXP.glob(p)
                       if (d / "args.yaml").exists() and finished(d)
                       and (d / "checkpoints" / ckpt).exists()})
        if not dirs:
            print(f"{label:36s} {0:4d}  no finished runs match {pat}")
            continue
        ms, hs = [], []
        for d in dirs:
            try:
                _, _, res = coverage(d, n=n, ckpt=ckpt, threshs=(tau,), weights=weights,
                                     alphas=(alpha,), gap=gap)
            except Exception as e:
                print(f"{label:36s} {d.name} FAILED: {type(e).__name__}: {e}")
                continue
            ms.append(next(iter(res.values())))
            hs.append(run_stats(d))
        if not ms:
            continue
        cov = np.array([100 * m["cov"] for m in ms])
        val = np.array([100 * m["sample_val"] for m in ms])
        con = np.array([100 * m["main"] for m in ms])
        isl = np.array([100 * m["island"] for m in ms])
        hits = np.array([h["hits"] for h in hs])
        first = [int(h["first"]) if np.isfinite(h["first"]) else -1 for h in hs]
        found = [f for f in first if f >= 0]
        med = int(np.median(found)) if found else -1
        print(f"{label:36s} {len(ms):4d} {mean_std(cov):>12s} {mean_std(val):>12s} "
              f"{mean_std(con):>12s} {mean_std(isl):>12s} "
              f"{(mean_std(hits) if np.isfinite(hits).any() else 'n/a'):>14s} "
              f"{len(found):>3d}/{len(first):<2d} {med:9d}  {np.round(isl, 1).tolist()}")

# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def floats(s):
    return tuple(float(t) for t in s.split(","))


def main():
    sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(prog="python -m expanse.evaluate")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("coverage")
    c.add_argument("--ckpt", default="last.pt")
    c.add_argument("--n", type=int, default=200_000)
    c.add_argument("--weights", default="model")
    c.add_argument("--tau", type=floats, default=THRESHOLDS)
    c.add_argument("--alpha", type=floats, default=(1.0,))
    c.add_argument("--gap", type=float, default=None)
    c.add_argument("dirs", nargs="+")

    t = sub.add_parser("table")
    t.add_argument("--ckpt", default="last.pt")
    t.add_argument("--n", type=int, default=200_000)
    t.add_argument("--weights", default="model")
    t.add_argument("--tau", type=float, default=0.05)
    t.add_argument("--alpha", type=float, default=1.0)
    t.add_argument("--gap", type=float, default=None)
    t.add_argument("groups", nargs="+")

    a = p.parse_args()
    if a.cmd == "coverage":
        print_coverage(a.dirs, a.n, a.ckpt, a.weights, a.tau, a.alpha, a.gap)
    else:
        table(a.groups, a.tau, a.alpha, a.n, a.weights, a.ckpt, a.gap)

if __name__ == "__main__":
    main()