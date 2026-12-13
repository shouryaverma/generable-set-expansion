"""
GEOM-Drugs on the drifting generator. What does not depend on the dataset is imported from
core_qm9. This module holds the problem setup with the atom-count cap, block widths read from the
tensors, the generator's FiLM width read from the model, and the probe run in chunks whose size
scales with the atom count, so memory stays at the level measured for 16 molecules of 43 atoms.

CUDA_VISIBLE_DEVICES= python -m expanse.core_geom    runs a CPU check of the shape logic
"""
import copy
import math
from types import SimpleNamespace

import torch

from adm.setups.molecules import GEOMDrugsProblemSetup
from adm.uncertainty import FlowFeatureExtractor
from expanse.core import VerifierPosterior
from expanse.core_qm9 import QM9Domain, QM9DriftGenerator, batch_shape, frontier_probe_qm9


# ---------------------------------------------------------------------------
# Graph operations with widths read from the tensors
# ---------------------------------------------------------------------------

def widths(x):
    g = x.graph
    return [g.ndata["x_t"].shape[-1], g.ndata["a_t"].shape[-1], g.ndata["c_t"].shape[-1],
            g.edata["e_t"].shape[-1]]


def block_slices(x, n, m_upper):
    """Index ranges of the four modality blocks in a flattened graph vector."""
    dx, da, dc, de = widths(x)
    out, i = [], 0
    for size in (n * dx, n * da, n * dc, m_upper * de):
        out.append((i, i + size))
        i += size
    return out


def flatten_batch(x):
    g = x.graph
    B = len(x)
    return torch.cat([g.ndata["x_t"].reshape(B, -1), g.ndata["a_t"].reshape(B, -1),
                      g.ndata["c_t"].reshape(B, -1), g.edata["e_t"][x.ue_mask].reshape(B, -1)],
                     dim=-1)


def unflatten_into(x, vec, n, m_upper):
    B = len(x)
    dx, da, dc, de = widths(x)
    (a0, a1), (b0, b1), (c0, c1), (d0, d1) = block_slices(x, n, m_upper)
    out = x.__class__(x.graph.clone(), x.ue_mask, x.n_idx, x.e_idx)
    g = out.graph
    g.ndata["x_t"] = vec[:, a0:a1].reshape(B * n, dx)
    g.ndata["a_t"] = vec[:, b0:b1].reshape(B * n, da)
    g.ndata["c_t"] = vec[:, c0:c1].reshape(B * n, dc)
    e = vec[:, d0:d1].reshape(B * m_upper, de)
    ed = g.edata["e_t"].clone()
    ed[x.ue_mask] = e
    ed[~x.ue_mask] = e
    g.edata["e_t"] = ed
    return out


# ---------------------------------------------------------------------------
# Domain and generator
# ---------------------------------------------------------------------------


class GEOMDomain(QM9Domain):
    """The verifier, feature space and metrics of QM9Domain on GEOM-Drugs, with the teacher's
    atom-count distribution cut at n_max. The cluster thresholds sit where the leader count of the
    teacher's samples is neither one nor the number of samples. Over 1600 valid samples it is 7,
    58, 335, 959 and 1447 at these thresholds and 1595 at 0.4."""

    CLUSTER_TAUS = (0.1, 0.15, 0.2, 0.25, 0.3)

    def __init__(self, device, n_max=50, feat_timestep=0.9, geometry_opt="mmff"):
        self.dev = device
        self.setup = GEOMDrugsProblemSetup({"mol_geometry_opt": geometry_opt, "n_max": n_max},
                                           device=device)
        self.base = self.setup.base_model

        frozen = copy.deepcopy(self.base)
        frozen.model.eval()
        for p in frozen.model.parameters():
            p.requires_grad_(False)
        self.phi_base = frozen
        self.phi = FlowFeatureExtractor(
            frozen,
            layer=self.setup.feature_layer,
            timestep=feat_timestep,
            postprocess=self.setup.postprocess_features,
        )

        x, kw = self.base.sample_p0(1)
        x, kw = self.base.preprocess(x, **kw)
        with torch.no_grad():
            self.dim = int(self.features(x, **kw).shape[1])

        self.scale = 1.0


def scalar_width(base):
    """Width of the vector field's scalar embedding, which the FiLM layer modulates."""
    lin = [m for m in base.model.vector_field.scalar_embedding.modules()
           if isinstance(m, torch.nn.Linear)]
    return lin[-1].out_features


def make_generator(base):
    return QM9DriftGenerator(base, hidden=scalar_width(base))


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------

def frontier_probe_geom(loop, n, steps, step_size, seed_h, h_max=1.0, h_min=0.1, alpha=1.0,
                        n_atoms=None, select=False, record=None, chunk=16, ref_atoms=43):
    """The probe of core_qm9 with a chunk of chunk * (ref_atoms / atoms)^2 queries per atom
    count, which keeps the memory of the backward pass at the level of chunk queries of
    ref_atoms atoms."""
    def size(k):
        return max(1, min(chunk, int(chunk * (ref_atoms / k) ** 2)))

    return frontier_probe_qm9(loop, n, steps, step_size, seed_h, h_max, h_min, alpha, n_atoms,
                              select, record, size)


# ---------------------------------------------------------------------------
# CPU check of the shape logic
# ---------------------------------------------------------------------------

def check():
    from expanse.run_qm9_flow import FlowLoop

    dev = torch.device("cpu")
    dom = GEOMDomain(dev, n_max=50)
    dom.scale = 0.3
    sizes = dom.sample_n_atoms(4000)
    print("sizes max %d mean %.1f" % (int(sizes.max()), float(sizes.float().mean())), flush=True)

    gen = make_generator(dom.base)
    print("scalar width %d  feature dim %d" % (scalar_width(dom.base), dom.dim), flush=True)

    na = torch.full((4,), 12, dtype=torch.long)
    x, kw = gen.sample_prior(4, n_atoms=na)
    n, m = batch_shape(x)
    v = flatten_batch(x)
    sl = block_slices(x, n, m)
    print("n %d  upper edges %d  vector %s  blocks %s  kwargs %s"
          % (n, m, tuple(v.shape), sl, {k: tuple(t.shape) for k, t in kw.items()
                                       if torch.is_tensor(t)}), flush=True)
    y = unflatten_into(x, v, n, m)
    ok = all(torch.allclose(x.graph.ndata[k], y.graph.ndata[k]) for k in ("x_t", "a_t", "c_t"))
    ok = ok and torch.allclose(x.graph.edata["e_t"][x.ue_mask], y.graph.edata["e_t"][x.ue_mask])
    print("round trip %s" % ok, flush=True)

    stub = SimpleNamespace(dom=dom, gen=gen, dev=dev, a=SimpleNamespace(expand_nfe=2))
    stub.base_forward_nfe = lambda x0, k, steps, al: FlowLoop.base_forward_nfe(stub, x0, k,
                                                                               steps, al)
    stub.flatten = flatten_batch
    stub.slices = lambda x: block_slices(x, *batch_shape(x))
    levels = tuple(0.3 * float(h) for h in "1.729,1.266,0.956,0.717,0.476,0.176".split(","))
    stub.unc = VerifierPosterior(in_dim=dom.dim, lengthscale=0.3 * 1.41, noise=math.log(2.0),
                                 levels=levels, device=dev)
    with torch.no_grad():
        x, kw = gen.sample_prior(8, n_atoms=torch.full((8,), 12, dtype=torch.long))
        f = dom.features(stub.base_forward_nfe(x, kw, 2, 1.0), **kw)
    stub.unc.update(f, (torch.arange(8) % 2).float())

    rec = {}
    q, qkw = frontier_probe_geom(stub, 3, 2, 0.05, 0.5, n_atoms=torch.full((3,), 12,
                                 dtype=torch.long), select=True, record=rec, chunk=2)
    print("probe  queries %d  kwargs %s  record %s"
          % (len(q), {k: tuple(t.shape) for k, t in qkw.items() if torch.is_tensor(t)}, rec),
          flush=True)


if __name__ == "__main__":
    check()