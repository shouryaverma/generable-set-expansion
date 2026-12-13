# drift/dump_numbers.py
'''
Numbers behind the 2D figures, from the arms expanse.figures_toy draws.

CUDA_VISIBLE_DEVICES="" pixi run --frozen --no-install python -m expanse.dump_numbers <section> [bound]
sections: results paradigms steps ablations frontier threshold density all
'''
import sys

import numpy as np
from scipy.stats import binomtest

from expanse.evaluate import THRESHOLDS
from expanse.figures import (ACTFLOW_NFES, NPTS, TAU, Arm, group_stats, log_mean, mean_sd,
                           metrics, pre_dirs, welch)
from expanse.figures_toy import (ABL_ARMS, ABL_SETTINGS, AF1, AF100, AF13, BOXES,
                               DENSITY_METHODS, DENSITY_REFS, DRIFT, FLOW1, FRONTIER_ARMS, GAPS,
                               GAPS_DENSITY, GENBO_VARIANTS, PARADIGMS, PRIMING, PRIORS, REC,
                               RESULT_ARMS, STEP_GAPS, STEP_ONE, SUB, THRESHOLD_ARMS, af_steps,
                               box_dirs, genbo_arm, prior_arm)

NAN = float("nan")
WIDTH = 58

RESULT_TESTS = ((DRIFT, AF1), (DRIFT, AF100), (DRIFT, AF13), (DRIFT, REC["drift"]),
                (PRIMING, AF1), (PRIMING, REC["priming"]), (FLOW1, AF1), (FLOW1, REC["flow1"]))


def pm(v):
    return "%6.1f+-%5.1f" % mean_sd(v)


def show(tag, s):
    if s is None:
        print("%-*s no finished runs" % (WIDTH, tag))
        return
    first = float(np.median(s["first"])) if s["first"] else NAN
    print("%-*s n=%d total %s comp %s conn %s val %s hits %s first %6.0f"
          % (WIDTH, tag, s["n"], pm(s["cov"]), pm(s["island"]), pm(s["main"]), pm(s["val"]),
             pm(s["hits"]), first))
    print("%-*s comp per seed %s" % (WIDTH, "", np.round(s["island"], 1).tolist()))


def compare(tag, a, b, keys=("cov", "island", "val")):
    if a is None or b is None:
        return
    for k in keys:
        d, p = welch(a[k], b[k])
        print("%-*s %-6s diff %+6.1f  p %.4f" % (WIDTH, tag, k, d, p))


def results():
    for tau in (TAU, 0.01):
        print("=" * 24, "RESULTS, tau %.2f" % tau)
        above = []
        for g in GAPS:
            pre = [metrics(d, "pretrained.pt", tau, 1.0, NPTS, gap=g) for d in pre_dirs("drift")]
            if pre:
                print("%-*s n=%d total %s comp %s"
                      % (WIDTH, "gap %.1f  Pre-trained" % g, len(pre),
                         pm([100 * m["cov"] for m in pre]), pm([100 * m["island"] for m in pre])))
            st = {a.label: a.stats(g, tau) for a in RESULT_ARMS}
            for a in RESULT_ARMS:
                if st[a.label] is not None:
                    show("gap %.1f  %s" % (g, a.label), st[a.label])
            for x, y in RESULT_TESTS:
                compare("gap %.1f  %s - %s" % (g, x.label, y.label), st[x.label], st[y.label])
            e = st[DRIFT.label]
            af = [s for s in (st[AF100.label], st[AF13.label]) if s is not None]
            if e is not None and af:
                above.append(mean_sd(e["cov"])[0] > max(mean_sd(s["cov"])[0] for s in af))
        if above:
            k = int(sum(above))
            print("Drifting total above the better ActFlow at 100 steps at %d of %d gaps, "
                  "sign test p %.4f" % (k, len(above), binomtest(k, len(above), 0.5).pvalue))


def paradigms():
    print("=" * 24, "PARADIGMS, covering against Rec-F and ActFlow at the same steps")
    for tau in (TAU, 0.01):
        print("-- tau %.2f" % tau)
        for p in PARADIGMS:
            for g in SUB:
                a, b, c = p.method.stats(g, tau), p.rec.stats(g, tau), p.actflow.stats(g, tau)
                show("gap %.1f  %s" % (g, p.method.label), a)
                show("gap %.1f  %s" % (g, p.rec.label), b)
                show("gap %.1f  %s" % (g, p.actflow.label), c)
                compare("gap %.1f  %s - Rec-F" % (g, p.name), a, b)
                compare("gap %.1f  %s - %s" % (g, p.name, p.actflow.label), a, c)


def steps():
    print("=" * 24, "SAMPLING STEPS, tau %.2f" % TAU)
    for g in STEP_GAPS:
        for k in ACTFLOW_NFES:
            show("gap %.1f  ActFlow (w=100), %d steps" % (g, k), af_steps(k).stats(g))
        for a in STEP_ONE:
            show("gap %.1f  %s" % (g, a.label), a.stats(g))

def ablations():
    for tau in (TAU, 0.01):
        print("=" * 24, "ABLATIONS, tau %.2f" % tau)
        for key, name, gap in ABL_SETTINGS:
            tag = "%s gap %.1f" % (name, gap)
            full = Arm("Full method", key).stats(gap, tau)
            show("%s  %s" % (tag, AF1.label), AF1.stats(gap, tau))
            for token, label in ABL_ARMS:
                a = Arm(label, key, token)
                s = full if token is None else a.stats(gap, tau)
                if s is None:
                    continue
                show("%s  %s" % (tag, label), s)
                if tau == TAU:
                    ds = a.dirs(gap)
                    print("%-*s travel %s  probe validity %s" % (
                        WIDTH, "", pm([log_mean(d, "travel") for d in ds]),
                        pm([100 * log_mean(d, "probe_valid") for d in ds])))
                if token is not None:
                    compare("%s  %s - full" % (tag, label), s, full)


def frontier():
    print("=" * 24, "FRONTIER")
    for a in FRONTIER_ARMS:
        for g in GAPS:
            ds = a.dirs(g)
            if not ds:
                continue
            print("%-*s n=%d travel %s  probe validity %s" % (
                WIDTH, "gap %.1f  %s" % (g, a.label), len(ds),
                pm([log_mean(d, "travel") for d in ds]),
                pm([100 * log_mean(d, "probe_valid") for d in ds])))


def threshold():
    print("=" * 24, "THRESHOLD")
    print("-- gap 2.0, every threshold")
    for a in THRESHOLD_ARMS:
        for t in THRESHOLDS:
            show("tau %.3f  %s" % (t, a.label), a.stats(2.0, t))
    print("-- tau 0.01, every gap")
    for a in THRESHOLD_ARMS:
        for g in GAPS:
            show("gap %.1f  %s" % (g, a.label), a.stats(g, 0.01))


def density():
    print("=" * 24, "VSD AND GENBO")
    for method, label in DENSITY_METHODS:
        for g in GAPS_DENSITY:
            for key, _ in PRIORS:
                show("gap %.1f  %s %s" % (g, label, key), prior_arm(method, key).stats(g))
    for g in GAPS_DENSITY:
        for a in DENSITY_REFS:
            show("gap %.1f  %s" % (g, a.label), a.stats(g))
    for b in BOXES:
        show("box %g  Drifting" % b, group_stats(box_dirs("drift", b), 2.0))
        for method, label in DENSITY_METHODS:
            show("box %g  %s" % (b, label),
                 group_stats(box_dirs(method, b), 2.0, kind="density"))
    print("-- GenBO regularizer")
    for label, reg in GENBO_VARIANTS:
        for key, _ in PRIORS:
            for g in GAPS_DENSITY:
                s = genbo_arm(label, reg, key).stats(g)
                if s is not None:
                    show("gap %.1f  %s %s" % (g, label, key), s)


SECTIONS = (("results", results), ("paradigms", paradigms), ("steps", steps),
            ("ablations", ablations), ("frontier", frontier), ("threshold", threshold),
            ("density", density))


def main():
    sys.stdout.reconfigure(line_buffering=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in SECTIONS:
        if which in (name, "all"):
            fn()


if __name__ == "__main__":
    main()