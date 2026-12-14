'''
Scores every arm at a matched compute budget, plus three diagnostics.

Every cell spends the same number of network evaluations, so the draw count is
set by the per-sample budget: n_draw = nfe_budget // nfe. Metrics are measured
on whatever that budget produces. Validity is therefore part of the result
rather than a filter applied before measurement, and nothing is censored: a cell
that produces no valid molecule records zeros, not a lower bound set by a cap.

Two families of numbers come out of each cell. The budget-matched family is
measured on the whole valid pool the budget produced and is the axis arms are
compared on. The fixed-n family, prefixed fixn_, is measured on a uniform
subsample of exactly --fix_n valid molecules and exists for the shape metrics
whose value depends on sample size; a cell that did not reach fix_n contributes
nothing to it, because a Vendi score at a different n is a different quantity.

python -m expanse.evaluate_qm9 score \
    --out experiments/results/qm9/qm9_budget.json \
    --nfe 1,4 --nfe_budget 16000 --teacher \
    --dirs experiments/qm9/qm9_s{0,1,2} experiments/qm9/qm9_rec_s{0,1,2}
python -m expanse.evaluate_qm9 score \
    --out experiments/results/qm9/qm9_budget_af.json \
    --nfe 1,4,100 --nfe_budget 16000 --actflow_dirs experiments/qm9/af_w10_s{0,1,2}
python -m expanse.evaluate_qm9 scaling
python -m expanse.evaluate_qm9 saturation
python -m expanse.evaluate_qm9 geometry
'''
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import DataStructs
from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect

from diffusiongym import construct_env
from diffusiongym.molecules import DDGraph, QM9BaseModel
from diffusiongym.rewards import DummyReward
from expanse.core_qm9 import QM9Domain, QM9DriftGenerator, project_target

class QM9Task:

    def domain(self, a, dev):
        return QM9Domain(dev, geometry_opt=a.mol_geometry_opt)

    def generator(self, dom):
        return QM9DriftGenerator(dom.base)

    def base_model(self, a, dev):
        return QM9BaseModel(device=dev)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def _valid_child(geometry_opt, path, q):
    """Built from scratch in the child, so nothing from the parent is pickled."""
    import torch
    from expanse.core_qm9 import QM9Domain
    g = torch.load(path, weights_only=False)
    dom = QM9Domain(torch.device("cpu"), geometry_opt=geometry_opt)
    n, ok = dom.valid_mols(g)
    q.put((n, len(ok)))


def valid_mols_guarded(dom, g, geometry_opt="mmff", timeout=600):
    """Verify one batch in a child process, via a temporary file.

    Graphs from a badly under-integrated sampler can crash RDKit's C++ layer.
    Only a child that dies by signal counts as zero valid; every other failure
    re-raises, because silently reporting zero would fabricate a result. The
    child returns a count, so the molecules themselves are lost: this path is
    for survival checks, not for scoring.
    """
    import tempfile
    import torch.multiprocessing as tmp
    ctx = tmp.get_context("spawn")
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        path = f.name
    try:
        torch.save(g.to("cpu"), path)
        q = ctx.Queue()
        p = ctx.Process(target=_valid_child, args=(geometry_opt, path, q))
        p.start()
        try:
            n, n_ok = q.get(timeout=timeout)
            p.join(timeout=30)
            return n, n_ok
        except Exception:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
                raise RuntimeError("verifier timed out after %ds" % timeout)
            if p.exitcode is not None and p.exitcode < 0:
                print("      verifier killed by signal %d, counting batch as 0 valid"
                      % -p.exitcode, flush=True)
                return len(g), 0
            raise
    finally:
        Path(path).unlink(missing_ok=True)


def verify(dom, g, guarded, geometry_opt):
    """A batch of graphs to (graphs seen, valid molecules). The guarded path can
    only return a count, so a batch it rescues contributes to the denominator
    and to nothing else; that is recorded rather than hidden."""
    if not guarded:
        return dom.valid_mols(g)
    n, n_ok = valid_mols_guarded(dom, g, geometry_opt=geometry_opt)
    if n_ok == 0:
        return n, []
    return dom.valid_mols(g)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def sample_nfe(base, gen, n, nsteps, alpha, dev):
    nsteps = max(1, int(nsteps))
    x0, kw = base.sample_p0(n)
    x0, kw = base.preprocess(x0, **kw)
    gen._set_film(alpha, x0.n_idx, dev)
    try:
        x = x0
        with torch.no_grad():
            for k in range(nsteps - 1):
                t = torch.full((len(x0),), k / nsteps, device=dev)
                xp = project_target(base.forward(x, t, apply_softmax=True,
                                                 remove_com=True))
                tn = torch.full((len(x0),), (k + 1) / nsteps, device=dev)
                x = base.scheduler.alpha(xp, tn) * xp + base.scheduler.beta(xp, tn) * x0
            tl = torch.full((len(x0),), (nsteps - 1) / nsteps, device=dev)
            out = base.forward(x, tl, apply_softmax=True, remove_com=True)
    finally:
        gen._clear_film()
    return out


def draw_budget(dom, gen, env, nfe, n_draw, batch, alpha, dev, log_every=1600,
                guarded=False, geometry_opt="mmff"):
    """Spend exactly n_draw draws. The running marks record how many valid
    molecules the first d draws had produced, so a prefix of the budget can be
    scored later without sampling again."""
    mols, n_graphs, drawn, marks = [], 0, 0, []
    t0 = time.perf_counter()
    next_log = log_every
    while drawn < n_draw:
        b = min(batch, n_draw - drawn)
        if env is not None:
            with torch.no_grad():
                g = env.sample(b, pbar=False).latent
        else:
            g = sample_nfe(dom.base, gen, b, nfe, alpha, dev)
        n, ok = verify(dom, g, guarded, geometry_opt)
        n_graphs += n
        mols += ok
        drawn += b
        marks.append((drawn, len(mols)))
        if drawn >= next_log:
            next_log += log_every
            print("      %d/%d drawn, %d valid (%.1f%%), %.0fs"
                  % (drawn, n_draw, len(mols), 100.0 * len(mols) / max(drawn, 1),
                     time.perf_counter() - t0), flush=True)
    return mols, n_graphs, marks, time.perf_counter() - t0


def valids_at(marks, d):
    """Valid molecules produced within the first d draws."""
    n = 0
    for drawn, cnt in marks:
        if drawn > d:
            break
        n = cnt
    return n


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def metrics_of(dom, mols, n_graphs):
    if not mols:
        return {}
    return dom.metrics_from_mols(mols, n_graphs, len(mols), new_centers=[])


def empty_metrics(dom):
    """What a cell that produced no valid molecule is worth. These are genuine
    zeros at this budget, not missing data, and recording them keeps the arm on
    the axis instead of leaving a gap that reads as untested."""
    m = {"vendi": 0.0, "new_total": 0.0, "ref_frac": 0.0, "outside": 0.0}
    m.update({"cov%g" % t: 0.0 for t in dom.CLUSTER_TAUS})
    return m


def scaling_fit(dom, mols, marks, n_graphs, n_draw, nfe, full, fits):
    """Coverage against compute spent, fitted over prefixes of the same budget.
    The exponent is the growth rate of coverage in compute, which is the
    quantity the few-step claim is about; fitting it over prefixes costs no
    extra sampling."""
    taus = dom.CLUSTER_TAUS
    xs, ys = [], {t: [] for t in taus}
    for f in sorted(set(fits)):
        d = max(1, int(round(f * n_draw)))
        nv = valids_at(marks, d)
        if nv < 2:
            continue
        if d >= n_draw:
            m = full
        else:
            m = metrics_of(dom, mols[:nv], int(round(n_graphs * d / n_draw)))
        xs.append(d * nfe)
        for t in taus:
            ys[t].append(max(float(m.get("cov%g" % t, 0.0)), 1.0))
    out = {}
    if len(xs) >= 2:
        lx = np.log(xs)
        for t in taus:
            slope, inter = np.polyfit(lx, np.log(ys[t]), 1)
            out["exp%g" % t] = float(slope)
            out["pref%g" % t] = float(np.exp(inter))
    return out


def score_cell(dom, gen, env, nfe, a, dev, alpha=1.0, rng=None):
    """One (arm, checkpoint, NFE, alpha) cell at the matched compute budget."""
    rng = rng or np.random.default_rng(0)
    n_draw = max(1, a.nfe_budget // max(1, nfe))
    mols, n_graphs, marks, wall = draw_budget(
        dom, gen, env, nfe, n_draw, a.batch, alpha, dev,
        guarded=a.guarded_verify, geometry_opt=a.mol_geometry_opt)

    n_valid = len(mols)
    nfe_total = n_draw * nfe
    r = {"nfe_per_sample": nfe, "nfe_budget": a.nfe_budget, "n_draw": n_draw,
         "nfe_total": nfe_total, "n_graphs": n_graphs, "n_valid": n_valid,
         "sample_val": n_valid / n_draw, "wall_s": wall,
         "samples_per_s": n_draw / max(wall, 1e-9),
         "valid_per_s": n_valid / max(wall, 1e-9),
         "valid_per_1e4_nfe": 1e4 * n_valid / nfe_total}
    if n_valid:
        r["draws_per_valid"] = n_draw / n_valid
        r["nfe_per_valid"] = nfe_total / n_valid

    full = metrics_of(dom, mols, n_graphs) or empty_metrics(dom)
    r.update(full)
    for t in dom.CLUSTER_TAUS:
        k = "cov%g" % t
        if k in r:
            r["covper%g" % t] = 1e4 * float(r[k]) / nfe_total
    r["new_per_1e4_nfe"] = 1e4 * float(r.get("new_total", 0.0)) / nfe_total

    sizes = sorted(int(x) for x in a.fix_n.split(","))
    r["fixn_sizes"] = sizes
    r["fixn_n"] = max([n for n in sizes if n_valid >= n], default=0)
    for n in sizes:
        if n_valid == 0:
            # No molecules is zero diversity at every size, not missing data.
            for k, v in empty_metrics(dom).items():
                r["fix%d_%s" % (n, k)] = v
            continue
        if n_valid < n:
            continue
        idx = np.sort(rng.choice(n_valid, n, replace=False))
        m = metrics_of(dom, [mols[int(i)] for i in idx],
                       int(round(n_graphs * n / n_valid)))
        for k, v in m.items():
            r["fix%d_%s" % (n, k)] = v

    r.update(scaling_fit(dom, mols, marks, n_graphs, n_draw, nfe, full,
                         [float(x) for x in a.fits.split(",")]))
    return r


def actflow_env(task, a, ckpt, nfe, dev):
    """ActFlow saves a plain base_model state dict. It must not be loaded into
    the domain's base, which the generator and the feature extractor wrap."""
    m = task.base_model(a, dev)
    m.model.eval()
    m.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False))
    return m, construct_env(m, DummyReward(), nfe)


def flush(out, path):
    """Write after every cell, so a crash in a later cell does not discard the
    rows already scored."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)


def emit(out, row, meta, path):
    row.update(meta)
    out.append(row)
    print("   ", json.dumps({k: round(v, 4) for k, v in row.items()
                             if isinstance(v, float)}), flush=True)
    flush(out, path)


def checkpoints(d, drift):
    out = []
    for ck in sorted((d / "checkpoints").glob("*.pt")):
        if drift and ck.name == "ckpt_0.pt":
            continue
        if ck.name.startswith("ckpt_") or ck.name == "last.pt" or (drift and ck.name == "pretrained.pt"):
            out.append(ck)
    return out


def cell_rng(*keys):
    """Seed torch and numpy from the cell identity, so a cell's draws do not
    depend on which other cells were scored before it."""
    import hashlib
    h = hashlib.sha256("|".join(str(k) for k in keys).encode()).digest()
    s = int.from_bytes(h[:8], "little") % (2 ** 63)
    torch.manual_seed(s)
    return np.random.default_rng(s)


def score(a, task):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dom = task.domain(a, dev)
    n_ref = dom.build_reference(a.ref_pool, n=a.ref_n, radius=a.ref_radius,
                                cache=a.ref_cache)
    print("reference packing: %d centers at radius %.2f" % (n_ref, a.ref_radius),
          flush=True)

    nfes = [int(x) for x in a.nfe.split(",")]
    alphas = [float(x) for x in a.alphas.split(",")]
    print("budget %d NFE per cell: draws %s"
          % (a.nfe_budget, {f: a.nfe_budget // f for f in nfes}), flush=True)
    out = []

    if a.teacher:
        for nfe in sorted(set(nfes + [a.teacher_nfe])):
            print("=== teacher / nfe %d ===" % nfe, flush=True)
            t = task.base_model(a, dev)
            t.model.eval()
            env = construct_env(t, DummyReward(), nfe)
            rng = cell_rng(a.seed, "teacher", nfe)
            emit(out, score_cell(dom, None, env, nfe, a, dev, rng=rng),
                 {"run": "teacher", "ckpt": "-", "alpha": 1.0}, a.out)
            del t, env
            torch.cuda.empty_cache()

    gen = task.generator(dom)
    for d in a.dirs:
        d = Path(d)
        for ck in checkpoints(d, drift=True):
            blob = torch.load(ck, map_location=dev, weights_only=False)
            if "vf" not in blob:
                print("%s/%s: not a drift checkpoint, skipping" % (d.name, ck.name))
                continue
            gen.vf.load_state_dict(blob["vf"])
            gen.film.load_state_dict(blob["film"])
            del blob
            for nfe in nfes:
                for al in alphas:
                    print("=== %s / %s / nfe %d / alpha %.2f ==="
                          % (d.name, ck.name, nfe, al), flush=True)
                    rng = cell_rng(a.seed, d.name, ck.name, nfe, al)
                    emit(out, score_cell(dom, gen, None, nfe, a, dev, alpha=al,
                                         rng=rng),
                         {"run": d.name, "ckpt": ck.name, "alpha": al}, a.out)

    for d in a.actflow_dirs:
        d = Path(d)
        for ck in checkpoints(d, drift=False):
            blob = torch.load(ck, map_location=dev, weights_only=False)
            if "vf" in blob:
                print("%s/%s: drift checkpoint in actflow_dirs, skipping"
                      % (d.name, ck.name))
                continue
            del blob
            for nfe in nfes:
                print("=== %s / %s / nfe %d ===" % (d.name, ck.name, nfe),
                      flush=True)
                m, env = actflow_env(task, a, ck, nfe, dev)
                rng = cell_rng(a.seed, d.name, ck.name, nfe)
                emit(out, score_cell(dom, None, env, nfe, a, dev, rng=rng),
                     {"run": d.name, "ckpt": ck.name, "alpha": 1.0}, a.out)
                del m, env
                torch.cuda.empty_cache()

    flush(out, a.out)
    print("wrote %d rows to %s" % (len(out), a.out))


# ---------------------------------------------------------------------------
# Diagnostic: cluster count against sample size
# ---------------------------------------------------------------------------

def teacher_fingerprints(dom, n, batch, num_steps, cache):
    if cache is not None and Path(cache).exists():
        with open(cache, "rb") as f:
            bits = pickle.load(f)
        print("loaded %d cached fingerprints from %s" % (len(bits), cache), flush=True)
        return [DataStructs.CreateFromBitString(b) for b in bits][:n]

    env = construct_env(dom.base, DummyReward(), num_steps)
    fps, drawn, t0 = [], 0, time.perf_counter()
    while len(fps) < n:
        with torch.no_grad():
            s = env.sample(batch, pbar=False)
        _, ok = dom.valid_mols(s.latent)
        fps += [GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in ok]
        drawn += batch
        el = time.perf_counter() - t0
        print("  valid %d/%d  drawn %d  %.0fs  eta %.0fs"
              % (len(fps), n, drawn, el, el * (n - len(fps)) / max(len(fps), 1)),
              flush=True)

    fps = fps[:n]
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump([DataStructs.BitVectToText(x) for x in fps], f)
        print("cached %d fingerprints to %s" % (len(fps), cache), flush=True)
    return fps


def outside_frac(dom, fps):
    cut = 1.0 - dom.ref_radius
    n = 0
    for f in fps:
        if max(DataStructs.BulkTanimotoSimilarity(f, dom.ref_fps)) < cut:
            n += 1
    return n / max(len(fps), 1)


def pair_distinct_frac(fps, tau, cap=1000):
    sub = fps[:cap]
    vals = []
    for i in range(len(sub) - 1):
        s = np.asarray(DataStructs.BulkTanimotoSimilarity(sub[i], sub[i + 1:]))
        vals.append(s < tau)
    return float(np.concatenate(vals).mean())


def scaling(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dom = QM9Domain(dev)
    fps = teacher_fingerprints(dom, a.n, a.batch, a.num_steps, a.cache)
    subsets = [k for k in (int(x) for x in a.subsets.split(",")) if k <= len(fps)]

    for t in (float(x) for x in a.taus.split(",")):
        pd = pair_distinct_frac(fps, t)
        pred = (lambda N: np.log(N) / np.log(1.0 / pd)) if 0 < pd < 1 else (lambda N: float("nan"))
        print("tau %.2f   pairs distinct %.4f   predicted K = log(N)/%.5f"
              % (t, pd, np.log(1.0 / pd) if 0 < pd < 1 else float("nan")), flush=True)
        for k in subsets:
            vals = [dom.n_clusters([fps[i] for i in np.random.permutation(len(fps))[:k]], t)
                    for _ in range(a.reps)]
            m = float(np.mean(vals))
            print("  N %5d  cov %7.1f +- %5.1f   cov/log(N) %6.2f   predicted %6.1f"
                  % (k, m, float(np.std(vals)), m / np.log(k), pred(k)), flush=True)

    if a.outside:
        n_ref = dom.build_reference(a.ref_pool, n=a.ref_n, radius=a.ref_radius,
                                    cache=a.ref_cache)
        print("reference packing: %d centers at radius %.2f"
              % (n_ref, a.ref_radius), flush=True)
        for k in subsets:
            vals = [outside_frac(dom, [fps[i] for i in
                                       np.random.permutation(len(fps))[:k]])
                    for _ in range(a.reps)]
            print("  N %5d  outside %7.4f +- %6.4f"
                  % (k, float(np.mean(vals)), float(np.std(vals))), flush=True)


# ---------------------------------------------------------------------------
# Diagnostic: reference packing saturation
# ---------------------------------------------------------------------------

def pool_fingerprints(dom, pool_path, n, batch, cache):
    if cache is not None and Path(cache).exists():
        with open(cache, "rb") as f:
            bits = pickle.load(f)
        print("loaded %d cached pool fingerprints" % len(bits), flush=True)
        return [DataStructs.CreateFromBitString(b) for b in bits][:n]

    pool = torch.load(pool_path, weights_only=False)[:n]
    fps, t0 = [], time.perf_counter()
    for i in range(0, len(pool), batch):
        g = DDGraph.collate([p[1] for p in pool[i:i + batch]]).to(dom.dev)
        for m in dom.setup._graph_to_mols(dom.discretize(g)):
            if m is not None and dom.setup._is_mol_valid(m):
                fps.append(GetMorganFingerprintAsBitVect(m, 2, nBits=2048))
        el = time.perf_counter() - t0
        print("  decoded %d/%d  valid %d  %.0fs  eta %.0fs"
              % (i + batch, len(pool), len(fps), el,
                 el * (len(pool) - i - batch) / max(i + batch, 1)), flush=True)

    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump([DataStructs.BitVectToText(x) for x in fps], f)
        print("cached %d pool fingerprints to %s" % (len(fps), cache), flush=True)
    return fps


def pack(fps, radius):
    cut = 1.0 - radius
    centers = []
    for f in fps:
        if not centers or max(DataStructs.BulkTanimotoSimilarity(f, centers)) < cut:
            centers.append(f)
    return centers


def saturation(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dom = QM9Domain(dev)

    with open(a.probe, "rb") as f:
        bits = pickle.load(f)
    probe = [DataStructs.CreateFromBitString(b) for b in bits]
    print("probe set: %d fresh teacher fingerprints" % len(probe), flush=True)

    pool = pool_fingerprints(dom, a.pool, a.pool_n, a.batch, a.cache)
    print("pool: %d valid fingerprints" % len(pool), flush=True)

    print("%8s %8s %8s %10s %8s" % ("radius", "ref_n", "centers", "outside", "s"))
    for r in [float(x) for x in a.radii.split(",")]:
        cut = 1.0 - r
        for n in [int(x) for x in a.ref_ns.split(",")]:
            if n > len(pool):
                continue
            t0 = time.perf_counter()
            centers = pack(pool[:n], r)
            out = np.mean([
                max(DataStructs.BulkTanimotoSimilarity(f, centers)) < cut
                for f in probe
            ])
            print("%8.2f %8d %8d %10.4f %8.0f"
                  % (r, n, len(centers), out, time.perf_counter() - t0), flush=True)


# ---------------------------------------------------------------------------
# Diagnostic: feature distance against Tanimoto distance
# ---------------------------------------------------------------------------

def teacher_features(dom, n, batch, num_steps):
    env = construct_env(dom.base, DummyReward(), num_steps)
    feats, mols, seen = [], [], 0
    while len(mols) < n:
        with torch.no_grad():
            s = env.sample(batch, pbar=False)
            g, kw = dom.to_dev(s.latent, s.kwargs)
            f = dom.features(g, **kw).float()
        per = dom.setup._graph_to_mols(dom.discretize(s.sample))
        seen += len(per)
        for i, m in enumerate(per):
            if m is not None and dom.setup._is_mol_valid(m):
                mols.append(m)
                feats.append(f[i].cpu())
    return torch.stack(feats[:n]), mols[:n], seen


def pairwise(feats, mols):
    fd = torch.cdist(feats, feats).numpy()
    fps = [GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in mols]
    n = len(fps)
    td = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        td[i] = 1.0 - np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps))
    iu = np.triu_indices(n, 1)
    return fd[iu], td[iu]


def geometry(a):
    from scipy.stats import pearsonr, spearmanr

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dom = QM9Domain(dev, feat_timestep=a.feat_timestep)
    feats, mols, seen = teacher_features(dom, a.n, a.batch, a.num_steps)
    fd, td = pairwise(feats, mols)

    print("valid %d of %d drawn" % (len(mols), seen))
    print("feature dist   median %.4f  iqr %.4f  min %.4f  max %.4f"
          % (np.median(fd), np.subtract(*np.percentile(fd, [75, 25])), fd.min(), fd.max()))
    print("tanimoto dist  median %.4f  iqr %.4f  min %.4f  max %.4f"
          % (np.median(td), np.subtract(*np.percentile(td, [75, 25])), td.min(), td.max()))
    print("spearman %.4f   pearson %.4f" % (spearmanr(fd, td).statistic, pearsonr(fd, td)[0]))

    fmed = np.median(fd)
    for t in [float(x) for x in a.cov_taus.split(",")]:
        # a pair is a distinct cluster at cov{t} when tanimoto similarity < t
        distinct = td > (1.0 - t)
        if distinct.sum() == 0:
            print("cov%.2f  no distinct pairs" % t)
            continue
        print("cov%.2f  distinct pairs %.4f   of those, below median feature dist %.4f"
              % (t, distinct.mean(), (fd[distinct] < fmed).mean()))

    for r in [float(x) for x in a.thin_radii.split(",")]:
        abs_r = r * a.feature_scale
        print("thin_radius %.2f (abs %.4f)  pairs rejected %.4f"
              % (r, abs_r, (fd < abs_r).mean()))

    ell = a.feature_scale * 1.41
    for h in (0.717, 0.476, 0.176):
        L = (ell ** 2 + 2.0 * (h * a.feature_scale) ** 2) ** 0.5
        k = np.exp(-(fd ** 2) / (2.0 * L ** 2))
        print("probe_h %.3f  L_h %.4f  kernel median %.4f  min %.4f"
              % (h, L, np.median(k), k.min()))

def score_parser(s):
    s.add_argument("--out", type=str,
                   default="experiments/results/qm9/qm9_budget.json")
    s.add_argument("--nfe", type=str, default="1,4")
    s.add_argument("--nfe_budget", type=int, default=16000)
    s.add_argument("--fits", type=str, default="0.25,0.5,1.0")
    s.add_argument("--batch", type=int, default=64)
    s.add_argument("--alphas", type=str, default="1.0")
    s.add_argument("--teacher", action="store_true")
    s.add_argument("--teacher_nfe", type=int, default=100)
    s.add_argument("--ref_pool", type=str,
                   default="experiments/qm9/assets/qm9_pool_200k.pt")
    s.add_argument("--ref_cache", type=str,
                   default="experiments/qm9/assets/ref_r0.6.pkl")
    s.add_argument("--ref_n", type=int, default=20000)
    s.add_argument("--fix_n", type=str, default="100,200,400,800")
    s.add_argument("--ref_radius", type=float, default=0.6)
    s.add_argument("--dirs", nargs="*", default=[])
    s.add_argument("--actflow_dirs", nargs="*", default=[])
    s.add_argument("--mol_geometry_opt", type=str, default="mmff")
    s.add_argument("--guarded_verify", action="store_true")
    s.add_argument("--seed", type=int, default=0)

def reach(a):
    """Chemical reach of the queries of finished runs, from the queries.pkl each run writes.
    The first line is the number of clusters outside the reference found by the queries up to
    each round. The rows after it are the cluster counts of N valid queries drawn at random from
    the whole run, which is what a generator that matched the queries exactly would show in a
    cell with N valid molecules, so it is the ceiling that consolidation can reach from what
    was found."""
    from rdkit import Chem

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dom = QM9Domain(dev)
    dom.build_reference(a.ref_pool, n=a.ref_n, radius=a.ref_radius, cache=a.ref_cache)
    sizes = [int(x) for x in a.sizes.split(",")]
    marks = [int(x) for x in a.rounds.split(",")]
    rng = np.random.default_rng(0)
    params = Chem.SmilesParserParams()
    params.removeHs = False
    for d in a.dirs:
        d = Path(d)
        path = d / "queries.pkl"
        if not path.exists():
            print("%s: no queries.pkl, skipped" % d.name, flush=True)
            continue
        with open(path, "rb") as f:
            rounds = pickle.load(f)
        per_round = [[m for m in (Chem.MolFromSmiles(s, params) for s in r) if m is not None]
                     for r in rounds]
        flat = [m for r in per_round for m in r]
        print("%s: %d rounds, %d valid queries, %d distinct"
              % (d.name, len(rounds), len(flat), len({s for r in rounds for s in r})), flush=True)

        centers, cum = [], {}
        for k, r in enumerate(per_round):
            dom.reference_metrics(
                [GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in r], centers)
            if k + 1 in marks:
                cum[k + 1] = len(centers)
        print("  clusters outside the reference found by round: %s" % cum, flush=True)

        for n in sizes:
            if len(flat) < n:
                print("  N %5d  fewer valid queries than N" % n, flush=True)
                continue
            idx = rng.choice(len(flat), n, replace=False)
            fps = [GetMorganFingerprintAsBitVect(flat[int(i)], 2, nBits=2048) for i in idx]
            out = dom.reference_metrics(fps, [])
            print("  N %5d  cov0.2 %5.0f  cov0.3 %6.0f  new %6.0f  outside %.4f"
                  % (n, dom.n_clusters(fps, 0.2), dom.n_clusters(fps, 0.3),
                     out["new_total"], out["outside"]), flush=True)
            
# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(prog="python -m expanse.evaluate_qm9")
    sub = p.add_subparsers(dest="cmd", required=True)

    score_parser(sub.add_parser("score"))

    c = sub.add_parser("scaling")
    c.add_argument("--n", type=int, default=1000)
    c.add_argument("--batch", type=int, default=64)
    c.add_argument("--num_steps", type=int, default=100)
    c.add_argument("--subsets", type=str, default="50,100,200,400,800")
    c.add_argument("--taus", type=str, default="0.15,0.2,0.85")
    c.add_argument("--reps", type=int, default=5)
    c.add_argument("--cache", type=str, default="experiments/qm9/assets/cov_scaling_fps.pkl")
    c.add_argument("--outside", action="store_true")
    c.add_argument("--ref_pool", type=str, default="experiments/qm9/assets/qm9_pool_200k.pt")
    c.add_argument("--ref_cache", type=str, default="experiments/qm9/assets/ref_r0.8.pkl")
    c.add_argument("--ref_n", type=int, default=20000)
    c.add_argument("--ref_radius", type=float, default=0.8)

    r = sub.add_parser("saturation")
    r.add_argument("--pool", type=str, default="experiments/qm9/assets/qm9_pool_200k.pt")
    r.add_argument("--probe", type=str, default="experiments/qm9/assets/cov_scaling_fps.pkl")
    r.add_argument("--cache", type=str, default="experiments/qm9/assets/pool_fps_20k.pkl")
    r.add_argument("--pool_n", type=int, default=20000)
    r.add_argument("--batch", type=int, default=256)
    r.add_argument("--radii", type=str, default="0.6,0.7,0.8,0.85,0.9")
    r.add_argument("--ref_ns", type=str, default="5000,10000,20000")

    g = sub.add_parser("geometry")
    g.add_argument("--n", type=int, default=1000)
    g.add_argument("--batch", type=int, default=64)
    g.add_argument("--num_steps", type=int, default=100)
    g.add_argument("--feat_timestep", type=float, default=0.9)
    g.add_argument("--feature_scale", type=float, default=0.4604)
    g.add_argument("--thin_radii", type=str, default="0.25,0.6,1.0")
    g.add_argument("--cov_taus", type=str, default="0.15,0.2,0.85")

    q = sub.add_parser("reach")
    q.add_argument("--dirs", nargs="+", required=True)
    q.add_argument("--sizes", type=str, default="1000,2000,3500")
    q.add_argument("--rounds", type=str, default="50,100,150,200")
    q.add_argument("--ref_pool", type=str, default="experiments/qm9/assets/qm9_pool_200k.pt")
    q.add_argument("--ref_cache", type=str, default="experiments/qm9/assets/ref_r0.6.pkl")
    q.add_argument("--ref_n", type=int, default=20000)
    q.add_argument("--ref_radius", type=float, default=0.6)

    a = p.parse_args()
    {"score": lambda a: score(a, QM9Task()), "scaling": scaling, "saturation": saturation,
     "geometry": geometry, "reach": reach}[a.cmd](a)


if __name__ == "__main__":
    main()
