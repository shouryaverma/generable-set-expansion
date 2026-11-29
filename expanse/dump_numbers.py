# drift/dump_numbers.py
'''
Numbers behind the 2D figures, from the arms expanse.figures_toy draws.

CUDA_VISIBLE_DEVICES="" pixi run --frozen --no-install python -m expanse.dump_numbers <section> [bound]
sections: results paradigms steps invariance mechanism ablations controls sweeps threshold
          density all
'''
import sys

import numpy as np
from scipy.stats import binomtest

from expanse.evaluate import THRESHOLDS
from expanse.figures import (ACTFLOW_NFES, NPTS, TAU, Arm, group_stats, island_queries, mean_sd,
                           metrics, pre_dirs, seed_bound, welch)
from expanse.figures_toy import (ABL_ARMS, ABL_PARADIGMS, AF1, AF10, AF100, AF13, BOXES,
                               CONTROL_ARMS, CONTROL_GAPS, DENSITY_METHODS, DENSITY_REFS, DRIFT,
                               DRIFT_ALPHA, FLOW1, FLOW10, FLOW100, GAPS, GAPS_DENSITY,
                               GENBO_VARIANTS, INV_COVERS, INV_GAPS, INV_TESTS, MECH_ARMS,
                               MECH_GAPS, PARADIGMS, PRIMING, PRIORS, PUSH_ARMS, PUSH_GAPS, REC,
                               RESULT_ROWS, STEP_FLOWS, STEP_GAPS, SUB, SWEEPS, THRESHOLD_ARMS,
                               af_steps, box_dirs, genbo_arm, inv_arm, prior_arm, reach_groups)

NAN = float("nan")
WIDTH = 58

RESULT_TESTS = ((DRIFT, AF1), (DRIFT, AF100), (DRIFT, AF13), (DRIFT, REC["drift"]),
                (DRIFT_ALPHA, AF100), (PRIMING, AF1), (PRIMING, REC["priming"]),
                (FLOW1, AF1), (FLOW10, AF10), (FLOW100, AF100))
MECH_TESTS = (("Marginal, mixture", "Marginal"),
              ("Marginal, mixture", "No marginal, mixture"),
              ("Marginal", "No marginal"))
PUSH_TESTS = (("Probe + mixture", "Probe"), ("Rec-F + mixture", "Rec-F"), ("Probe", "Rec-F"))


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
    print("=" * 24, "RESULTS, tau %.2f" % TAU)
    above = []
    for g in GAPS:
        pre = [metrics(d, "pretrained.pt", TAU, 1.0, NPTS, gap=g) for d in pre_dirs("drift")]
        if pre:
            print("%-*s n=%d total %s comp %s"
                  % (WIDTH, "gap %.1f  Pre-trained" % g, len(pre),
                     pm([100 * m["cov"] for m in pre]), pm([100 * m["island"] for m in pre])))
        st = {}

        def get(a):
            if a.label not in st:
                st[a.label] = a.stats(g)
            return st[a.label]

        for _, arms in RESULT_ROWS:
            for a in arms:
                if a.label not in st:
                    show("gap %.1f  %s" % (g, a.label), get(a))
        for x, y in RESULT_TESTS:
            compare("gap %.1f  %s - %s" % (g, x.label, y.label), get(x), get(y))
        e = get(DRIFT)
        af = [s for s in (get(AF100), get(AF13)) if s is not None]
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
        for _, m, rec in STEP_FLOWS:
            show("gap %.1f  %s" % (g, m.label), m.stats(g))
            show("gap %.1f  %s" % (g, rec.label), rec.stats(g))
        show("gap %.1f  %s" % (g, DRIFT.label), DRIFT.stats(g))
        show("gap %.1f  %s" % (g, PRIMING.label), PRIMING.stats(g))


def invariance():
    print("=" * 24, "INVARIANCE")
    for g in INV_GAPS:
        for p in PARADIGMS:
            st = {}
            for c, label in INV_COVERS:
                a = inv_arm(p.key, c)
                if a is None:
                    continue
                st[c] = a.stats(g)
                show("gap %.1f  %s %s" % (g, p.name, label), st[c])
            show("gap %.1f  %s" % (g, p.actflow.label), p.actflow.stats(g))
            for x, y in INV_TESTS:
                if x in st and y in st:
                    compare("gap %.1f  %s %s - %s" % (g, p.name, x, y), st[x], st[y],
                            ("cov", "island"))


def mechanism():
    print("=" * 24, "PULL MARGINAL AND MIXTURE")
    for g in MECH_GAPS:
        st = {a.label: a.stats(g) for a in MECH_ARMS}
        for a in MECH_ARMS:
            show("gap %.1f  %s" % (g, a.label), st[a.label])
        for x, y in MECH_TESTS:
            compare("gap %.1f  %s - %s" % (g, x, y), st[x], st[y])
    print("-- Priming covers, rejections through unbalanced OT")
    for g in PUSH_GAPS:
        st = {a.label: a.stats(g) for a in PUSH_ARMS}
        for a in PUSH_ARMS:
            show("gap %.1f  Priming %s" % (g, a.label), st[a.label])
        show("gap %.1f  %s" % (g, AF1.label), AF1.stats(g))
        for x, y in PUSH_TESTS:
            compare("gap %.1f  Priming %s - %s" % (g, x, y), st[x], st[y])


def ablations():
    print("=" * 24, "ABLATIONS, gap 2")
    show("%s" % AF1.label, AF1.stats(2.0))
    for p in ABL_PARADIGMS:
        full = Arm("Full probe", p.key).stats(2.0)
        for token, label in ABL_ARMS:
            s = full if token is None else Arm(label, p.key, token).stats(2.0)
            show("%s  %s" % (p.name, label), s)
            if token is not None:
                compare("%s  %s - Full probe" % (p.name, label), s, full, ("cov", "island"))


def controls():
    print("=" * 24, "PROBE DIRECTION CONTROLS")
    for g in CONTROL_GAPS:
        for a in CONTROL_ARMS:
            show("gap %.1f  %s" % (g, a.label), a.stats(g))


def sweeps(with_bound):
    print("=" * 24, "SWEEPS, gap 2, alpha 1, tau %.2f" % TAU)
    found, missed = [], []
    for pat, xkey, _, name in SWEEPS:
        groups = reach_groups(pat % "2.0", xkey)
        for x in sorted(groups):
            ds = groups[x]
            comp = [100 * metrics(d, "last.pt", TAU, 1.0, NPTS, gap=2.0)["island"] for d in ds]
            ret = [island_queries(d, 2.0) for d in ds]
            text = "%-6s %6.3f n=%d comp %s retained %s" % (name, x, len(ds), pm(comp), pm(ret))
            if with_bound:
                b = [seed_bound(d, 2.0) for d in ds]
                text += " bound %s ratio %.2f" % (pm(b), np.nanmean(b) / max(np.mean(ret), 1e-9))
                for bb, cc in zip(b, comp):
                    if np.isfinite(bb):
                        (found if cc > 0 else missed).append(bb)
            print(text, flush=True)
    if with_bound:
        print("runs with zero component coverage: %d, largest bound %.2f"
              % (len(missed), max(missed) if missed else NAN))
        print("runs with component coverage: %d, smallest bound %.2f"
              % (len(found), min(found) if found else NAN))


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
            ("invariance", invariance), ("mechanism", mechanism), ("ablations", ablations),
            ("controls", controls), ("sweeps", lambda: sweeps("bound" in sys.argv[2:])),
            ("threshold", threshold), ("density", density))


def main():
    sys.stdout.reconfigure(line_buffering=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in SECTIONS:
        if which in (name, "all"):
            fn()


if __name__ == "__main__":
    main()