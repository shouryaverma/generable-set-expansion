'''
Prints the step sweep of QM9 from the matched-compute score files. A run's start is its
pretrained.pt and its trained value is the mean over ckpt_100, ckpt_150 and last. Only the cells
scored at the number of steps the run was trained at are printed, unless --all is given. ActFlow
is printed at its last checkpoint for each seed.

python -m expanse.dump_steps
python -m expanse.dump_steps --all
'''
import argparse
import glob
import json
import re
from collections import defaultdict

import numpy as np

KEYS = ["sample_val", "cov0.2", "cov0.3", "new_total", "outside"]
LATE = ("ckpt_100.pt", "ckpt_150.pt", "last.pt")
NAME = re.compile(r"(drift|prime|flow|qm9n|af_w10)(_rec)?(?:_n(\d))?_s(\d+)$")
ORDER = {"drift": 0, "prime": 1, "flow": 2}


def parse(run):
    m = NAME.match(run)
    if m is None:
        return None
    par, rec, k, seed = m.groups()
    par = "drift" if par == "qm9n" else par
    return par, "Rec-F" if rec else "method", int(k) if k else 4, int(seed)


def collect(pattern):
    cs = defaultdict(dict)
    for f in sorted(glob.glob("experiments/results/qm9/" + pattern)):
        with open(f) as fh:
            for r in json.load(fh):
                cs[r["run"]][(r["ckpt"], r["nfe_per_sample"])] = r
    return cs


def late_mean(cells, nfe):
    rs = [cells[(c, nfe)] for c in LATE if (c, nfe) in cells]
    if not rs:
        return None
    return {k: float(np.mean([r[k] for r in rs])) for k in KEYS}


def final_ckpt(cells, nfe):
    names = [c for (c, n) in cells if n == nfe]
    if "last.pt" in names:
        return "last.pt"
    names.sort(key=lambda c: int(re.sub(r"\D", "", c) or -1))
    return names[-1] if names else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()

    cs = collect("qm9_budget_steps_*.json")
    runs = []
    for run in cs:
        p = parse(run)
        if p is not None and p[0] in ORDER:
            runs.append((ORDER[p[0]], p[2], p[1] != "method", p[3], run, p))
    runs.sort()
    for _, k, _, seed, run, (par, arm, _, _) in runs:
        for nfe in (1, 2, 3, 4):
            if nfe != k and not a.all:
                continue
            s = cs[run].get(("pretrained.pt", nfe))
            t = late_mean(cs[run], nfe)
            if s is None or t is None:
                continue
            print("%-6s %-6s train %d  at %d  s%d  val %.3f -> %.3f  cov0.2 %5.0f -> %5.0f  "
                  "cov0.3 %5.0f -> %5.0f (%.2f)  new %5.0f -> %5.0f  outside %.3f -> %.3f"
                  % (par, arm, k, nfe, seed, s["sample_val"], t["sample_val"],
                     s["cov0.2"], t["cov0.2"], s["cov0.3"], t["cov0.3"],
                     t["cov0.3"] / max(s["cov0.3"], 1.0), s["new_total"], t["new_total"],
                     s["outside"], t["outside"]))

    af = collect("qm9_budget_af.json")
    print("ActFlow, last checkpoint")
    for run in sorted(af):
        for nfe in (1, 2, 3, 4, 100):
            c = final_ckpt(af[run], nfe)
            if c is None:
                continue
            r = af[run][(c, nfe)]
            print("%-10s at %-3d val %.3f  cov0.2 %5.0f  cov0.3 %5.0f  new %5.0f  outside %.3f"
                  % (run, nfe, r["sample_val"], r["cov0.2"], r["cov0.3"], r["new_total"], r["outside"]))


if __name__ == "__main__":
    main()