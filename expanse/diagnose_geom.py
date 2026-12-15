"""
Failure analysis of the GEOM-Drugs start generator against its teacher. Draws from the distilled
generator at several step counts and from the teacher, and reports for each which test of the
verifier the rejected graphs fail, the number of fragments, the bond density, the atom-class
histogram and the validity by atom count. The validity of the scorer's own verifier is printed
beside the one computed here as a check.

python -m expanse.diagnose_geom --ckpt experiments/geom/assets/distilled.pt
"""
import argparse
import time

import numpy as np
import torch
from flowmol.analysis.molecule_builder import bond_type_to_idx
from rdkit import Chem

from diffusiongym import construct_env
from diffusiongym.molecules.rewards.utils import is_not_fragmented, is_valid
from diffusiongym.rewards import DummyReward
from expanse.evaluate_geom import GeomTask
from expanse.evaluate_qm9 import sample_nfe

FAILURES = ("degree", "fragmented", "valence", "no_mol", "error")


def failure_reason(mol):
    """The first test that mol fails, in the order of passes_graph_checks and then is_valid."""
    if mol is None:
        return "no_mol"
    try:
        table = Chem.GetPeriodicTable()
        for atom in mol.GetAtoms():
            top = max(table.GetValenceList(atom.GetAtomicNum()))
            if top > 0 and atom.GetDegree() > top + 3:
                return "degree"
        if not is_not_fragmented(mol):
            return "fragmented"
        return "valid" if is_valid(mol) else "valence"
    except Exception:
        return "error"


class Record:
    def __init__(self, n_types):
        self.sizes, self.why, self.frags = [], [], []
        self.atoms = torch.zeros(n_types, dtype=torch.long)
        self.bonded = 0
        self.pairs = 0
        self.scorer_valid = 0


def pick(store, name):
    keys = store.keys()
    return store[name + "_1"] if name + "_1" in keys else store[name + "_t"]


def tally(dom, g, rec):
    d = dom.discretize(g)
    mols = dom.setup._graph_to_mols(d)
    rec.sizes += torch.bincount(d.n_idx.cpu(), minlength=len(mols)).tolist()
    rec.why += [failure_reason(m) for m in mols]
    rec.frags += [len(Chem.GetMolFrags(m)) if m is not None else 0 for m in mols]
    rec.atoms += torch.bincount(pick(d.graph.ndata, "a").argmax(-1).cpu(),
                                minlength=len(rec.atoms))
    bonds = pick(d.graph.edata, "e")[d.ue_mask].argmax(-1).cpu()
    rec.bonded += int((bonds != bond_type_to_idx[None]).sum())
    rec.pairs += int(bonds.numel())
    rec.scorer_valid += len(dom.valid_mols(g)[1])


def draw(dom, n, batch, produce, rec, label):
    drawn, t0 = 0, time.perf_counter()
    while drawn < n:
        b = min(batch, n - drawn)
        with torch.no_grad():
            g = produce(b)
            tally(dom, g, rec)
        drawn += b
        if drawn % 400 < b:
            print("    %s %d/%d  %.0fs" % (label, drawn, n, time.perf_counter() - t0), flush=True)


def bin_names(edges):
    names, lo = [], 0
    for hi in edges:
        names.append("%d-%d" % (lo + 1, hi))
        lo = hi
    names.append(">%d" % lo)
    return names


def bin_validity(rec, edges):
    sizes = np.array(rec.sizes)
    valid = np.array([w == "valid" for w in rec.why])
    out, lo = [], 0
    for hi in list(edges) + [10 ** 9]:
        m = (sizes > lo) & (sizes <= hi)
        out.append((int(m.sum()), float(valid[m].mean()) if m.any() else float("nan")))
        lo = hi
    return out


def report(name, rec, atom_names, edges):
    n = len(rec.why)
    valid = np.array([w == "valid" for w in rec.why])
    sizes = np.array(rec.sizes)
    print("%s  draws %d  valid %.4f  scorer %.4f" % (name, n, valid.mean(), rec.scorer_valid / n),
          flush=True)
    print("  fail   " + "  ".join("%s %.3f" % (k, np.mean([w == k for w in rec.why]))
                                  for k in FAILURES), flush=True)
    built = np.array([f for f in rec.frags if f > 0])
    if len(built):
        print("  fragments per built graph  mean %.2f  more than one %.3f"
              % (built.mean(), (built > 1).mean()), flush=True)
    print("  bonds per atom %.3f  bonded share of atom pairs %.4f"
          % (rec.bonded / sizes.sum(), rec.bonded / rec.pairs), flush=True)
    total = int(rec.atoms.sum())
    print("  atoms  " + "  ".join("%s %.3f" % (s, c / total)
                                  for s, c in zip(atom_names, rec.atoms.tolist()) if c),
          flush=True)
    print("  validity by size  " + "  ".join("%s %.3f (n %d)" % (b, v, c) for b, (c, v)
                                            in zip(bin_names(edges), bin_validity(rec, edges))),
          flush=True)


def main():
    p = argparse.ArgumentParser(prog="python -m expanse.diagnose_geom")
    p.add_argument("--ckpt", type=str, default="experiments/geom/assets/distilled.pt")
    p.add_argument("--steps", type=str, default="4,8,16")
    p.add_argument("--n_student", type=int, default=2000)
    p.add_argument("--n_teacher", type=int, default=1000)
    p.add_argument("--teacher_nfe", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--n_max", type=int, default=50)
    p.add_argument("--mol_geometry_opt", type=str, default="mmff")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = GeomTask()
    dom = task.domain(a, dev)
    names = list(dom.setup.atom_type_map)

    gen = task.generator(dom)
    blob = torch.load(a.ckpt, map_location=dev, weights_only=False)
    if "vf" not in blob or "film" not in blob:
        raise SystemExit("%s holds %s, not a drift checkpoint" % (a.ckpt, list(blob)[:8]))
    gen.vf.load_state_dict(blob["vf"])
    gen.film.load_state_dict(blob["film"])
    del blob

    teacher_model = task.base_model(a, dev)
    teacher_model.model.eval()
    env = construct_env(teacher_model, DummyReward(), a.teacher_nfe)
    torch.manual_seed(a.seed)
    teacher = Record(len(names))
    draw(dom, a.n_teacher, a.batch, lambda b: env.sample(b, pbar=False).latent, teacher,
         "teacher")
    del env, teacher_model
    torch.cuda.empty_cache()

    edges = sorted({int(x) for x in np.quantile(teacher.sizes, [0.25, 0.5, 0.75])})
    print("size bins from the teacher's quartiles: %s" % bin_names(edges), flush=True)
    report("teacher %d steps" % a.teacher_nfe, teacher, names, edges)

    students = []
    for k in [int(x) for x in a.steps.split(",")]:
        torch.manual_seed(a.seed + k)
        rec = Record(len(names))
        draw(dom, a.n_student, a.batch, lambda b: sample_nfe(dom.base, gen, b, k, 1.0, dev), rec,
             "student %d" % k)
        report("student %d steps" % k, rec, names, edges)
        students.append((k, rec))

    print("student validity over teacher validity, by size", flush=True)
    ref = bin_validity(teacher, edges)
    for k, rec in students:
        row = bin_validity(rec, edges)
        print("  %2d steps  " % k + "  ".join(
            "%s %.2f" % (b, s[1] / t[1] if t[1] > 0 else float("nan"))
            for b, s, t in zip(bin_names(edges), row, ref)), flush=True)


if __name__ == "__main__":
    main()