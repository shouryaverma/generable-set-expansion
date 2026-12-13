import copy
import math
import pickle
from pathlib import Path

import dgl
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import DataStructs
from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect
from vendi_score import molecule_utils, vendi

from adm.setups.molecules import QM9ProblemSetup
from adm.uncertainty import FlowFeatureExtractor
from diffusiongym import construct_env
from diffusiongym.molecules import DDGraph, QM9BaseModel
from diffusiongym.rewards import DummyReward
from expanse.core import query_score

FEAT_DIM = 256


# ---------------------------------------------------------------------------
# Graph operations
# ---------------------------------------------------------------------------

def flatten_batch(x, n, m_upper):
    g = x.graph
    B = len(x)
    xs = g.ndata["x_t"].view(B, n * 3)
    a = g.ndata["a_t"].view(B, n * 5)
    c = g.ndata["c_t"].view(B, n * 6)
    e = g.edata["e_t"][x.ue_mask].view(B, m_upper * 5)
    return torch.cat([xs, a, c, e], dim=-1)


def unflatten_into(x, vec, n, m_upper):
    B = len(x)
    g = x.graph
    dx, da, dc, de = (g.ndata["x_t"].shape[-1], g.ndata["a_t"].shape[-1],
                      g.ndata["c_t"].shape[-1], g.edata["e_t"].shape[-1])
    i = 0
    xs = vec[:, i:i + n * dx].reshape(B * n, dx); i += n * dx
    a = vec[:, i:i + n * da].reshape(B * n, da); i += n * da
    c = vec[:, i:i + n * dc].reshape(B * n, dc); i += n * dc
    e = vec[:, i:i + m_upper * de].reshape(B * m_upper, de)

    out = x.__class__(x.graph.clone(), x.ue_mask, x.n_idx, x.e_idx)
    g = out.graph
    g.ndata["x_t"] = xs
    g.ndata["a_t"] = a
    g.ndata["c_t"] = c
    ed = g.edata["e_t"].clone()
    ed[x.ue_mask] = e
    ed[~x.ue_mask] = e
    g.edata["e_t"] = ed
    return out


def project_bonds(x, h_idx, none_idx=0, single_idx=1):
    g = x.graph
    a = g.ndata["a_t"].argmax(dim=-1)
    is_h = (a == h_idx)
    if not bool(is_h.any()):
        return x

    src, dst = g.edges()
    e = g.edata["e_t"].clone()
    touches_h = is_h[src] | is_h[dst]

    # Cap at single: move all higher bond orders onto the single-bond class.
    if bool(touches_h.any()):
        hi = e[touches_h].clone()
        keep = torch.zeros_like(hi)
        keep[:, none_idx] = hi[:, none_idx]
        keep[:, single_idx] = hi[:, single_idx + 1:].max(dim=-1).values.maximum(hi[:, single_idx])
        e[touches_h] = keep

    # One bond per hydrogen: keep the strongest, zero the rest.
    bonded = e.argmax(dim=-1) != none_idx
    for node in torch.nonzero(is_h).flatten().tolist():
        inc = torch.nonzero((src == node) & bonded).flatten()
        if len(inc) <= 1:
            continue
        best = inc[e[inc, single_idx].argmax()]
        drop = inc[inc != best]
        e[drop] = 0.0
        e[drop, none_idx] = 1.0

    e[~x.ue_mask] = e[x.ue_mask]
    g.edata["e_t"] = e
    return x


def project_target(x):
    out = x.__class__(x.graph.clone(), x.ue_mask, x.n_idx, x.e_idx)
    g = out.graph
    for key in ("a_t", "c_t"):
        v = g.ndata[key]
        hard = F.one_hot(v.argmax(dim=-1), v.shape[-1]).type_as(v)
        g.ndata[key] = hard + (v - v.detach())

    e = g.edata["e_t"]
    hard_e = F.one_hot(e.argmax(dim=-1), e.shape[-1]).type_as(e)
    hard_e = hard_e + (e - e.detach())
    hard_e = hard_e.clone()
    hard_e[~out.ue_mask] = hard_e[out.ue_mask]
    g.edata["e_t"] = hard_e

    coms = dgl.readout_nodes(g, feat="x_t", op="mean")
    g.ndata["x_t"] = g.ndata["x_t"] - coms[out.n_idx]
    return out


def perturb_graph(x, sigma):
    g = x.graph
    g.ndata["x_t"] = g.ndata["x_t"] + sigma * torch.randn_like(g.ndata["x_t"])
    g.ndata["a_t"] = g.ndata["a_t"] + sigma * torch.randn_like(g.ndata["a_t"])
    g.ndata["c_t"] = g.ndata["c_t"] + sigma * torch.randn_like(g.ndata["c_t"])
    g.edata["e_t"] = g.edata["e_t"] + sigma * torch.randn_like(g.edata["e_t"])
    g.edata["e_t"][~x.ue_mask] = g.edata["e_t"][x.ue_mask]
    init_coms = dgl.readout_nodes(g, feat="x_t", op="mean")
    g.ndata["x_t"] = g.ndata["x_t"] - init_coms[x.n_idx]
    return x


def batch_shape(x):
    n = int(x.graph.batch_num_nodes()[0].item())
    m_upper = int(x.ue_mask.view(len(x), -1).sum(dim=1)[0].item())
    return n, m_upper


def block_slices(n, m_upper):
    """Index ranges of the four modality blocks in a flattened graph vector."""
    a = n * 3
    b = a + n * 5
    c = b + n * 6
    d = c + m_upper * 5
    return [(0, a), (a, b), (b, c), (c, d)]


def block_rms(vec, slices):
    return torch.stack([vec[:, s:e].pow(2).mean().clamp_min(1e-8).sqrt()
                        for s, e in slices])


def apply_block_scale(vec, slices, w, invert=False):
    out = vec.clone()
    for (s, e), wi in zip(slices, w):
        out[:, s:e] = vec[:, s:e] * wi if invert else vec[:, s:e] / wi
    return out


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class QM9DriftGenerator(nn.Module):

    def __init__(self, base_model: QM9BaseModel, hidden: int = 256):
        super().__init__()
        self.base = base_model
        self.vf = base_model.model.vector_field

        self.film = nn.Sequential(
            nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, 2 * hidden)
        ).to(base_model.device)
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

        self._sc = None
        self._sh = None
        self.vf.scalar_embedding.register_forward_hook(self._film_hook)

    def _film_hook(self, module, inputs, output):
        if self._sc is None:
            return output
        return output * (1.0 + self._sc) + self._sh

    def _set_film(self, alpha, n_idx, device):
        a = torch.as_tensor(alpha, dtype=torch.float32, device=device).reshape(-1, 1)
        if a.shape[0] == 1:
            a = a.expand(int(n_idx.max().item()) + 1, 1)
        la = a.clamp_min(1.0).log()
        sc, sh = self.film(la).chunk(2, dim=-1)
        sc, sh = la * sc, la * sh
        self._sc, self._sh = sc[n_idx], sh[n_idx]

    def _clear_film(self):
        self._sc, self._sh = None, None

    def sample_prior(self, n, n_atoms=None):
        x, kw = self.base.sample_p0(n, n_atoms=n_atoms)
        return self.base.preprocess(x, **kw)

    def forward(self, n, alpha=1.0, n_atoms=None, prior=None):
        if prior is None:
            x, kw = self.sample_prior(n, n_atoms=n_atoms)
        else:
            x, kw = prior
        t = torch.zeros(len(x), device=x.device)
        self._set_film(alpha, x.n_idx, x.device)
        try:
            out = self.base.forward(x, t, apply_softmax=True, remove_com=True)
        finally:
            self._clear_film()
        return out, kw

    @torch.no_grad()
    def sample(self, n, alpha=1.0, batch_size=64, n_atoms=None):
        outs = []
        left, off = n, 0
        while left > 0:
            b = min(batch_size, left)
            na = None if n_atoms is None else n_atoms[off:off + b]
            out, _ = self.forward(b, alpha=alpha, n_atoms=na)
            outs.append(out)
            left -= b
            off += b
        return outs

    def trainable_parameters(self, mode="both"):
        if mode == "vf":
            return list(self.vf.parameters())
        if mode == "film":
            return list(self.film.parameters())
        return list(self.vf.parameters()) + list(self.film.parameters())


# ---------------------------------------------------------------------------
# Domain
# ---------------------------------------------------------------------------

class QM9Domain:

    CLUSTER_TAUS = (0.15, 0.2, 0.3, 0.4, 0.5)

    def __init__(self, device, feat_timestep=0.9, geometry_opt="mmff"):
        self.dev = device
        self.setup = QM9ProblemSetup({"mol_geometry_opt": geometry_opt}, device=device)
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

    def features(self, graph, **kwargs):
        if graph.device != self.dev:
            graph, kwargs = self.to_dev(graph, kwargs)
        devs = [self.dev] if self.dev.type == "cuda" else []
        with torch.random.fork_rng(devices=devs):
            torch.manual_seed(getattr(self, "feature_seed", 0))
            return self.phi(graph, **kwargs)

    def feature_scale(self, n=512, batch_size=64, num_steps=100):
        env = construct_env(self.base, DummyReward(), num_steps)
        feats, drawn = [], 0
        while drawn < n:
            b = min(batch_size, n - drawn)
            with torch.no_grad():
                s = env.sample(b, pbar=False)
                g, kw = self.to_dev(s.latent, s.kwargs)
                feats.append(self.features(g, **kw).float())
            drawn += b
        stacked = torch.cat(feats, 0)
        iu = torch.triu_indices(len(stacked), len(stacked), offset=1)
        return float(torch.cdist(stacked, stacked)[iu[0], iu[1]].median())

    def discretize(self, graph):
        return self.setup._postprocess_graph(self.base.postprocess(graph).to("cpu"))

    def verify(self, graph, kwargs=None):
        g = self.discretize(graph)
        return self.setup.validity(g, kwargs or {}).to(self.dev)

    def mols(self, graph):
        return self.setup._graph_to_mols(self.discretize(graph))

    def sample_n_atoms(self, n):
        return self.base.model.sample_n_atoms(n)

    def n_clusters(self, fps, tau):
        centers = []
        for f in fps:
            if not centers or max(DataStructs.BulkTanimotoSimilarity(f, centers)) < tau:
                centers.append(f)
        return len(centers)

    def valid_mols(self, graph):
        per = self.setup._graph_to_mols(self.discretize(graph))
        return len(per), [m for m in per if m is not None and self.setup._is_mol_valid(m)]

    def metrics_from_mols(self, mols, n_total, n_valid, new_centers=None):
        if len(mols) == 0:
            out = {f"cov{t}": 0.0 for t in self.CLUSTER_TAUS}
            out.update({"vendi": 0.0, "sample_val": 0.0, "val": 0.0,
                        "ref_hit": 0.0, "ref_frac": 0.0, "new": 0.0,
                        "new_total": 0.0, "outside": 0.0})
            return out
        fps = [GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in mols]
        K = molecule_utils.get_tanimoto_K(mols)
        frac = n_valid / max(n_total, 1)
        out = {f"cov{t}": float(self.n_clusters(fps, t)) for t in self.CLUSTER_TAUS}
        out.update({"vendi": float(vendi.score_K(K)),
                    "sample_val": float(frac), "val": float(frac)})
        out.update(self.reference_metrics(fps, new_centers))
        return out

    def metrics(self, graphs, kwargs_list=None):
        mols, n_total = [], 0
        for g in graphs:
            n, ok = self.valid_mols(g)
            n_total += n
            mols += ok
        return self.metrics_from_mols(mols, n_total, len(mols))

    def to_dev(self, graph, kwargs):
        kw = {k: (v.to(self.dev) if torch.is_tensor(v) else v)
              for k, v in (kwargs or {}).items()}
        return graph.to(self.dev), kw

    def pretrain_features(self, n, batch_size=64, num_steps=100):
        env = construct_env(self.base, DummyReward(), num_steps)
        feats, kept, seen = [], 0, 0
        while kept < n:
            with torch.no_grad():
                s = env.sample(batch_size, pbar=False)
            v = self.setup.validity(self.discretize(s.sample), {})
            seen += len(v)
            if int(v.sum()) == 0:
                continue
            g, kw = self.to_dev(s.latent, s.kwargs)
            with torch.no_grad():
                f = self.features(g, **kw)
            feats.append(f[v.to(f.device)])
            kept += int(v.sum())
        return torch.cat(feats, 0)[:n], seen

    def build_reference(self, pool_path, n=20000, radius=0.6, batch=256, cache=None):
        if cache is not None and Path(cache).exists():
            with open(cache, "rb") as f:
                blob = pickle.load(f)
            self.ref_fps = [DataStructs.CreateFromBitString(b) for b in blob["bits"]]
            self.ref_radius = float(blob["radius"])
            return len(self.ref_fps)

        pool = torch.load(pool_path, weights_only=False)[:n]
        cut = 1.0 - float(radius)
        centers = []
        for i in range(0, len(pool), batch):
            g = DDGraph.collate([p[1] for p in pool[i:i + batch]]).to(self.dev)
            for m in self.setup._graph_to_mols(self.discretize(g)):
                if m is None or not self.setup._is_mol_valid(m):
                    continue
                fp = GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
                if not centers or max(DataStructs.BulkTanimotoSimilarity(fp, centers)) < cut:
                    centers.append(fp)

        self.ref_fps = centers
        self.ref_radius = float(radius)
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            with open(cache, "wb") as f:
                pickle.dump({"bits": [DataStructs.BitVectToText(c) for c in centers],
                             "radius": float(radius)}, f)
        return len(centers)

    def reference_metrics(self, fps, new_centers=None):
        ref = getattr(self, "ref_fps", None)
        if not ref or not fps:
            return {"ref_hit": 0.0, "ref_frac": 0.0, "new": 0.0, "outside": 0.0}

        cut = 1.0 - self.ref_radius
        hit = np.zeros(len(ref), dtype=bool)
        outside, new = 0, [] if new_centers is None else new_centers
        n_new_before = len(new)

        for fp in fps:
            s = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, ref))
            if s.max() >= cut:
                hit |= s >= cut
                continue
            outside += 1
            if not new or max(DataStructs.BulkTanimotoSimilarity(fp, new)) < cut:
                new.append(fp)

        return {"ref_hit": float(hit.sum()),
                "ref_frac": float(hit.mean()),
                "new": float(len(new) - n_new_before),
                "new_total": float(len(new)),
                "outside": outside / max(len(fps), 1)}


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------

def probe_chunk_qm9(loop, n, steps, step_size, seed_h, h_max=1.0, h_min=0.1, alpha=1.0,
                    n_atoms=None, select=False, record=None):
    """Ascend the posterior variance in the generator's latent space for n queries that share
    an atom count, and pick the query.

    seed_h and step_size are per coordinate in the block-normalized latent metric, so the reach
    sqrt(dim) * (seed_h + steps * step_size) is comparable across design spaces. The variance is
    evaluated on the features of the same expand_nfe decode the verifier labels. The ascent
    direction is the gradient of minus the log kernel mass, which has the direction of the
    variance gradient and does not vanish where the variance saturates. Without select the
    query is the end of the path. With select it is the point on the path, seed included, whose
    decode has the largest query_score at bandwidth h_min. record receives the mean number of
    steps to the query times step_size, and the fraction of queries at their seed.
    """
    dom, gen, unc, dev = loop.dom, loop.gen, loop.unc, loop.dev
    nfe = loop.a.expand_nfe

    x0, kw = gen.sample_prior(n, n_atoms=n_atoms)
    nn_, m_upper = batch_shape(x0)
    sl = loop.slices(x0)
    v0 = loop.flatten(x0)
    w = block_rms(v0, sl)
    z = apply_block_scale(v0, sl, w)
    z = (z + seed_h * torch.randn_like(z)).detach()
    step_abs = step_size * math.sqrt(z.shape[1])

    def decode(zz):
        return unflatten_into(x0, apply_block_scale(zz, sl, w, invert=True), nn_, m_upper)

    def features_of(zz):
        xq = decode(zz)
        gen._set_film(alpha, xq.n_idx, dev)
        try:
            out = loop.base_forward_nfe(xq, kw, nfe, alpha)
            return dom.features(out, **kw)
        finally:
            gen._clear_film()

    if steps <= 0 or unc.n_obs == 0:
        if record is not None:
            record["travel"], record["at_seed"] = 0.0, 1.0
        return decode(z), kw

    li_q = unc.level_index(dom.scale * h_min)
    best, best_s = None, None
    best_k = torch.zeros(len(z), device=z.device)

    lo, hi = math.log(max(h_min, 1e-6)), math.log(max(h_max, 1e-6))
    for k in range(steps):
        h = math.exp(hi + (lo - hi) * (k / max(steps - 1, 1)))
        li = unc.level_index(dom.scale * h)

        zr = z.detach().requires_grad_(True)
        f = features_of(zr)

        if select:
            s_k = query_score(unc, f.detach(), li_q)
            if best is None:
                best, best_s = z.clone(), s_k
            else:
                up = s_k > best_s
                best = torch.where(up[:, None], z, best)
                best_s = torch.where(up, s_k, best_s)
                best_k = torch.where(up, torch.full_like(best_k, float(k)), best_k)

        lse, _ = unc.terms(f, li)
        (g,) = torch.autograd.grad(-lse.sum(), zr)
        g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        z = (zr + step_abs * g).detach()

    if select:
        with torch.no_grad():
            s_k = query_score(unc, features_of(z), li_q)
        up = s_k > best_s
        best = torch.where(up[:, None], z, best)
        best_k = torch.where(up, torch.full_like(best_k, float(steps)), best_k)
        z = best
    else:
        best_k = torch.full_like(best_k, float(steps))

    if record is not None:
        record["travel"] = float(best_k.mean()) * step_size
        record["at_seed"] = float((best_k == 0).float().mean())
    return decode(z), kw


def frontier_probe_qm9(loop, n, steps, step_size, seed_h, h_max=1.0, h_min=0.1, alpha=1.0,
                       n_atoms=None, select=False, record=None, chunk=32):
    """The round's queries, probed one atom count at a time in chunks of at most chunk queries.
    n_atoms holds one count per query, and the queries of each distinct count form a group.
    chunk is a number or a function of the atom count. The gradient is normalized per query, so
    chunks are independent. Only the block scale of the prior is estimated per chunk. Chunking
    bounds the memory of the backward pass through the decode."""
    counts = n_atoms.detach().cpu()
    size_of = chunk if callable(chunk) else (lambda k: chunk)
    outs, kws, recs = [], [], []
    for k in torch.unique(counts).tolist():
        total = int((counts == k).sum())
        size = max(1, int(size_of(k)))
        for lo in range(0, total, size):
            m = min(size, total - lo)
            rec = {}
            na = torch.full((m,), int(k), dtype=torch.long, device=loop.dev)
            x, kw = probe_chunk_qm9(loop, m, steps, step_size, seed_h, h_max, h_min, alpha, na,
                                    select, rec)
            outs.append(x)
            kws.append(kw)
            recs.append((m, rec))

    if record is not None:
        for key in ("travel", "at_seed"):
            record[key] = sum(m * r[key] for m, r in recs) / n
    if len(outs) == 1:
        return outs[0], kws[0]

    items = [x.to("cpu")[i] for x in outs for i in range(len(x))]
    merged = type(outs[0]).collate(items).to(loop.dev)
    kw = {k: (torch.cat([d[k] for d in kws]) if torch.is_tensor(kws[0][k]) and kws[0][k].dim() > 0
              else kws[0][k]) for k in kws[0]}
    return merged, kw