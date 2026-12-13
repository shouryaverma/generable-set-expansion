"""
Offline test of the probe on the saved state of a finished QM9 run. The generator and the
observations of the posterior are read from the checkpoint, and the posterior is rebuilt at each
lengthscale. For every setting the probe makes rounds of per_round queries against a fixed
posterior, and the known positives grow by the queries that survive the thinning of the loop.

valid     fraction of queries the verifier accepts
dist      median distance of the valid queries to the known positives, in feature scales
kept      valid queries that survive thinning, per query
kept_out  kept queries outside the reference packing, per query

python -m expanse.check_probe --ckpt experiments/qm9/old/qm9_s0/checkpoints/last.pt
"""
import argparse
import itertools
import math
import time

import torch
from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect

from expanse.core import VerifierPosterior
from expanse.run_qm9_flow import FlowLoop, build_parser


def load_loop(ckpt, dev):
    blob = torch.load(ckpt, map_location=dev, weights_only=False)
    a = build_parser().parse_args(["--dir", "logs"])
    for k, v in blob["args"].items():
        if k != "dir" and hasattr(a, k):
            setattr(a, k, v)
    loop = FlowLoop(a, dev)
    loop.load(ckpt)
    return loop, blob["unc"]


def set_posterior(loop, st, ell, m):
    s = loop.dom.scale
    levels = tuple(s * float(h) for h in loop.a.levels.split(","))
    unc = VerifierPosterior(in_dim=loop.dom.dim, lengthscale=s * ell, noise=loop.a.gp_noise,
                            levels=levels, device=loop.dev)
    X, y = st["X"], st["y"]
    m = len(X) if m <= 0 else min(m, len(X))
    unc.update(X[:m].to(loop.dev), y[:m].to(loop.dev))
    loop.unc = unc
    return X[:m][y[:m] > 0.5].to(loop.dev)


def spacing(pos, scale):
    nn = []
    for i in range(0, len(pos), 2048):
        d = torch.cdist(pos[i:i + 2048], pos)
        d[torch.arange(d.shape[0]), torch.arange(i, i + d.shape[0])] = float("inf")
        nn.append(d.min(dim=1).values)
    nn = torch.cat(nn) / scale
    q = torch.quantile(nn, torch.tensor([0.1, 0.5, 0.9], device=nn.device))
    med = float(torch.cdist(pos[:2000], pos[:2000]).median()) / scale
    return [float(v) for v in q], med


def measure(loop, pos, rounds, per_round, guided, seed):
    dom, dev = loop.dom, loop.dev
    torch.manual_seed(seed)
    pos = pos.clone()
    r = loop.thin_radius
    q = valid = kept = kept_out = 0
    dist, travel, at_seed = [], [], []
    t0 = time.perf_counter()
    for _ in range(rounds):
        s = loop.sample(per_round, alpha=1.0, guided=guided)
        per = dom.mols(s.sample)
        ok = [m is not None and dom.setup._is_mol_valid(m) for m in per]
        with torch.no_grad():
            f = dom.features(s.latent.to(dev), **s.kwargs).float()
        if guided:
            travel.append(loop.probe_rec.get("travel", 0.0))
            at_seed.append(loop.probe_rec.get("at_seed", 1.0))
        q += len(ok)
        for i, good in enumerate(ok):
            if not good:
                continue
            valid += 1
            d = float(torch.cdist(f[i:i + 1], pos).min())
            dist.append(d / dom.scale)
            if d < r:
                continue
            kept += 1
            fp = GetMorganFingerprintAsBitVect(per[i], 2, nBits=2048)
            kept_out += int(dom.reference_metrics([fp], None)["outside"] > 0.5)
            pos = torch.cat([pos, f[i:i + 1]], 0)
    dist = torch.tensor(dist) if dist else torch.zeros(1)
    return {"valid": valid / q, "dist": float(dist.median()), "kept": kept / q,
            "kept_out": kept_out / q,
            "travel": sum(travel) / max(len(travel), 1),
            "at_seed": sum(at_seed) / max(len(at_seed), 1),
            "s": (time.perf_counter() - t0) / rounds}


def row(tag, m, r):
    print("%-5s %-34s valid %.3f  dist %.3f  kept %.3f  kept_out %.3f  travel %.3f  "
          "at_seed %.3f  s/round %.1f"
          % (tag, m, r["valid"], r["dist"], r["kept"], r["kept_out"], r["travel"], r["at_seed"],
             r["s"]), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="experiments/qm9/old/qm9_s0/checkpoints/last.pt")
    p.add_argument("--ell", default="1.41,0.7,0.35,0.18")
    p.add_argument("--groups", default="1,4")
    p.add_argument("--seed_h", default="0.5")
    p.add_argument("--steps", default="20")
    p.add_argument("--select", default="1")
    p.add_argument("--obs", default="1000,0")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--per_round", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loop, st = load_loop(a.ckpt, dev)
    s = loop.dom.scale
    print("scale %.4f, thin radius %.4f, %d observations, lengthscale_base in the run %.2f"
          % (s, loop.thin_radius, len(st["X"]), loop.a.lengthscale_base), flush=True)

    for m in [int(v) for v in a.obs.split(",")]:
        pos = set_posterior(loop, st, loop.a.lengthscale_base, m)
        q, med = spacing(pos, s)
        print("\nobservations %d, positives %d, nearest positive 10/50/90%% %.3f %.3f %.3f, "
              "median pair %.3f (feature scales)"
              % (m if m > 0 else len(st["X"]), len(pos), q[0], q[1], q[2], med), flush=True)
        row("own", "-", measure(loop, pos, a.rounds, a.per_round, False, a.seed))
        grid = itertools.product(a.ell.split(","), a.groups.split(","), a.seed_h.split(","),
                                 a.steps.split(","), a.select.split(","))
        for ell, groups, seed_h, steps, sel in grid:
            pos = set_posterior(loop, st, float(ell), m)
            loop.a.probe_groups = int(groups)
            loop.a.probe_seed_h = float(seed_h)
            loop.a.probe_steps = int(steps)
            loop.a.probe_select = bool(int(sel))
            fine = math.sqrt(float(ell) ** 2 + 2.0 * (0.176) ** 2)
            tag = "ell %s L %.2f groups %s h %s steps %s sel %s" % (ell, fine, groups, seed_h,
                                                                    steps, sel)
            row("probe", tag, measure(loop, pos, a.rounds, a.per_round, True, a.seed))


if __name__ == "__main__":
    main()