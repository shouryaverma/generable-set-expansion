"""
Subsets of the GEOM-Drugs distillation pool for the pool-size and validity-filter test. Writes
next to the pool geom_pool_5k.pt (the first 5000 pairs), geom_pool_valid.pt (the pairs whose
target passes the verifier) and geom_pool_match.pt (the leading pairs, as many as the valid file
holds, unfiltered), and the pair count of each as a .n file.

python -m expanse.pool_subsets
"""
import argparse
from pathlib import Path

import torch

from diffusiongym.molecules import DDGraph
from expanse.core_geom import GEOMDomain
from expanse.diagnose_geom import failure_reason


def valid_mask(dom, pool, batch):
    mask = []
    for i in range(0, len(pool), batch):
        g = DDGraph.collate([p[1] for p in pool[i:i + batch]]).to(dom.dev)
        mols = dom.setup._graph_to_mols(dom.discretize(g))
        mask += [failure_reason(m) == "valid" for m in mols]
        if (i // batch) % 20 == 0:
            print("  checked %d/%d  valid %d" % (len(mask), len(pool), sum(mask)), flush=True)
    return mask


def save(items, path):
    tmp = Path(str(path) + ".part")
    torch.save(items, str(tmp))
    tmp.replace(path)
    Path(str(path)[:-3] + ".n").write_text("%d\n" % len(items))
    print("wrote %s  %d pairs" % (path, len(items)), flush=True)


def main():
    p = argparse.ArgumentParser(prog="python -m expanse.pool_subsets")
    p.add_argument("--pool", type=str, default="experiments/geom/assets/geom_pool.pt")
    p.add_argument("--small", type=int, default=5000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n_max", type=int, default=50)
    a = p.parse_args()

    dom = GEOMDomain(torch.device("cpu"), n_max=a.n_max)
    pool = torch.load(a.pool, weights_only=False)
    print("pool %d pairs" % len(pool), flush=True)

    mask = valid_mask(dom, pool, a.batch)
    valid = [x for x, m in zip(pool, mask) if m]
    print("valid targets %d of %d  (%.4f)" % (len(valid), len(pool), len(valid) / len(pool)),
          flush=True)

    root = Path(a.pool).parent
    save(pool[:a.small], root / "geom_pool_5k.pt")
    save(valid, root / "geom_pool_valid.pt")
    save(pool[:len(valid)], root / "geom_pool_match.pt")


if __name__ == "__main__":
    main()