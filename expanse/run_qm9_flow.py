"""
QM9 with the drifting generator distilled from the QM9 flow. Each round draws samples_per_iter
queries, labels them with the verifier, adds the valid ones to a buffer thinned in feature space
and fits the generator to the buffer with the drifting loss.

The method queries through the probe with query selection (--probe_select) and fits with the
rejections in the mixture. Without --probe_select the query is the end of the probe path,
--gamma_max 0 drops the rejections, and --no_uncertainty queries the model's own samples, which
is Rec-F.

Each run writes queries.pkl, the SMILES of the valid molecules it queried in every round. The
SMILES keep the hydrogens as atoms, so they must be parsed with removeHs False to reproduce the
fingerprints of the verifier's molecules.
"""
import argparse
import logging
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from rdkit import Chem
from scipy.optimize import linear_sum_assignment
from diffusiongym import construct_env
from diffusiongym.molecules import DDGraph, QM9BaseModel
from diffusiongym.rewards import DummyReward

from expanse.core import VerifierPosterior, drift_loss, priming_loss
from expanse.core_qm9 import (QM9Domain, QM9DriftGenerator, apply_block_scale, batch_shape,
                              block_rms, block_slices, flatten_batch, frontier_probe_qm9,
                              project_target)


def setup_logger(folder, verbose):
    lg = logging.getLogger("drift_qm9_flow")
    lg.setLevel(logging.DEBUG if verbose else logging.INFO)
    lg.propagate = False
    fmt = logging.Formatter("[%(asctime)s] (%(levelname)s) %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    lg.handlers.clear()
    lg.addHandler(ch)
    fh = logging.FileHandler(folder / "log.txt")
    fh.setFormatter(fmt)
    lg.addHandler(fh)
    return lg


class _ProbeSample:
    def __init__(self, out, kw):
        self.sample = out
        self.latent = out
        self.kwargs = kw


class FlowLoop:
    gstat = (0.0, 0.0)
    skipped = 0

    def __init__(self, a, dev):
        self.a, self.dev = a, dev
        self.dom = QM9Domain(dev, feat_timestep=a.feat_timestep, geometry_opt=a.mol_geometry_opt)
        self.gen = QM9DriftGenerator(self.dom.base)
        self.params = self.gen.trainable_parameters(a.trainable)
        self.opt = torch.optim.AdamW(self.params, lr=a.lr, weight_decay=0.0)

        s = a.feature_scale
        if s <= 0:
            s = self.dom.feature_scale(n=a.scale_samples, batch_size=a.eval_batch_size,
                                       num_steps=a.num_steps)
        self.dom.scale = s
        levels = tuple(s * float(h) for h in a.levels.split(","))
        self.unc = VerifierPosterior(
            in_dim=self.dom.dim, lengthscale=s * a.lengthscale_base, noise=a.gp_noise,
            levels=levels, device=dev,
        )

        self.pos_by_n = {}
        self.neg_by_n = {}
        self.pos_f = torch.zeros(0, self.dom.dim, device=dev)
        self.thin_radius = s * a.thin_radius
        self.n_queries = 0
        self.n_accepted = 0
        self.R_list = tuple(float(r) for r in a.R_list.split(","))
        self.wstat = (0.0, 0.0, 0.0)
        self.anchor_val = 0.0
        self.anchor_pool = None
        self.new_centers = []
        self.probe_rec = {}
        self.query_smiles = []
        if a.ref_pool:
            self.dom.build_reference(a.ref_pool, n=a.ref_n, radius=a.ref_radius,
                                     cache=a.ref_cache)

    # ------------------------------------------------------------- queries

    def sample(self, n, alpha=1.0, guided=False):
        """One round of queries. Unguided queries are the model's own samples at query_nfe
        steps, each with a size drawn from the model. Guided queries come from the probe and are
        decoded at expand_nfe steps. The probe flattens a batch, so the queries are split over
        probe_groups atom counts drawn from the model's size distribution, and over a run they
        cover the same sizes as the model's own samples."""
        a = self.a
        self.probe_rec = {}
        if guided:
            counts = torch.as_tensor(self.dom.sample_n_atoms(a.probe_groups)).reshape(-1).cpu()
            n_atoms = counts[torch.arange(n) % len(counts)].long().to(self.dev)
            x0, kw = frontier_probe_qm9(
                self, n, a.probe_steps, a.probe_step, a.probe_seed_h,
                h_max=a.probe_h_max, h_min=a.probe_h_min, alpha=alpha, n_atoms=n_atoms,
                select=a.probe_select, record=self.probe_rec, chunk=a.probe_chunk,
            )
            nfe = a.expand_nfe
        else:
            x0, kw = self.gen.sample_prior(n)
            nfe = a.query_nfe
        self.gen._set_film(alpha, x0.n_idx, self.dev)
        try:
            with torch.no_grad():
                out = self.base_forward_nfe(x0, kw, nfe, alpha)
        finally:
            self.gen._clear_film()
        return _ProbeSample(out, kw)

    def base_forward_nfe(self, x0, kw, nsteps, alpha):
        base = self.dom.base
        nsteps = max(1, int(nsteps))
        x = x0
        for k in range(nsteps - 1):
            t = torch.full((len(x0),), k / nsteps, device=self.dev)
            xp = project_target(base.forward(x, t, apply_softmax=True, remove_com=True))
            tn = torch.full((len(x0),), (k + 1) / nsteps, device=self.dev)
            x = base.scheduler.alpha(xp, tn) * xp + base.scheduler.beta(xp, tn) * x0
        tl = torch.full((len(x0),), (nsteps - 1) / nsteps, device=self.dev)
        return base.forward(x, tl, apply_softmax=True, remove_com=True)

    def sample_nfe(self, n, nsteps, alpha=1.0, n_atoms=None, grad=False):
        base = self.dom.base
        nsteps = max(1, int(nsteps))
        x0, kw = base.sample_p0(n, n_atoms=n_atoms)
        x0, kw = base.preprocess(x0, **kw)
        self.gen._set_film(alpha, x0.n_idx, self.dev)
        try:
            ctx = torch.enable_grad() if grad else torch.no_grad()
            with ctx:
                x = x0
                for k in range(nsteps - 1):
                    t = torch.full((len(x0),), k / nsteps, device=self.dev)
                    out = base.forward(x, t, apply_softmax=True, remove_com=True)
                    xp = project_target(out)
                    tn = torch.full((len(x0),), (k + 1) / nsteps, device=self.dev)
                    x = base.scheduler.alpha(xp, tn) * xp + base.scheduler.beta(xp, tn) * x0
                tl = torch.full((len(x0),), (nsteps - 1) / nsteps, device=self.dev)
                out = base.forward(x, tl, apply_softmax=True, remove_com=True)
            return out, x0
        finally:
            self.gen._clear_film()

    # -------------------------------------------------------------- buffer

    def store_one(self, g, y, f=None):
        """A positive within thin_radius of a stored positive in feature space is dropped, so
        the buffer carries equal mass per verified design. Rejections are all kept."""
        if y and f is not None and self.thin_radius > 0 and len(self.pos_f):
            if float(torch.cdist(f.view(1, -1), self.pos_f).min()) < self.thin_radius:
                return False
        k = int(g.graph.num_nodes())
        buf = self.pos_by_n if y else self.neg_by_n
        buf.setdefault(k, []).append(g)
        if y and f is not None:
            self.pos_f = torch.cat([self.pos_f, f.view(1, -1).to(self.dev)], 0)
        return True

    def store(self, s, y, feats=None):
        lat = s.latent.to("cpu")
        kept = 0
        for i in range(len(y)):
            f = None if feats is None else feats[i]
            kept += int(self.store_one(lat[i], bool(y[i]), f))
        return kept

    def pick_bucket(self):
        keys = [k for k, v in self.pos_by_n.items() if v]
        if not keys:
            return None
        sizes = torch.tensor([float(len(self.pos_by_n[k])) for k in keys])
        return keys[int(torch.multinomial(sizes / sizes.sum(), 1).item())]

    def draw_items(self, buf, k, count):
        items = buf.get(k) or []
        if not items or count <= 0:
            return None
        idx = torch.randint(0, len(items), (count,)).tolist()
        return [items[i] for i in idx]

    def draw_bucket(self, buf, k, count):
        items = self.draw_items(buf, k, count)
        if items is None:
            return None
        return type(items[0]).collate(items).to(self.dev)

    def buffer_sizes(self):
        return (sum(len(v) for v in self.pos_by_n.values()),
                sum(len(v) for v in self.neg_by_n.values()))

    def anchor_buffer(self, logger):
        """Fill the buffer with n_anchor thinned positives from the pre-trained flow, and the
        posterior with every one of their draws."""
        a = self.a
        env0 = construct_env(self.dom.base, DummyReward(), a.num_steps)
        got, drawn, stalled = 0, 0, 0
        while got < a.n_anchor and drawn < a.anchor_max_draws:
            with torch.no_grad():
                s0 = env0.sample(a.eval_batch_size, pbar=False)
            drawn += a.eval_batch_size
            v0 = self.dom.verify(s0.sample, s0.kwargs).cpu()
            with torch.no_grad():
                f0 = self.dom.features(s0.latent.to(self.dev), **s0.kwargs)
            lat0 = s0.latent.to("cpu")
            if not a.no_uncertainty:
                self.unc.update(f0, v0.float().to(self.dev))
            before = got
            for j in range(len(v0)):
                if v0[j] and self.store_one(lat0[j], True, f0[j]):
                    got += 1
            stalled = stalled + 1 if got == before else 0
            if drawn % (20 * a.eval_batch_size) == 0:
                logger.info("anchor: %d/%d kept from %d drawn" % (got, a.n_anchor, drawn))
            if stalled >= a.anchor_stall_batches:
                logger.info("anchor: thinning saturated at %d points after %d draws, %d "
                            "consecutive batches kept nothing; thin_radius %.4f is above the "
                            "packing radius of the feature space"
                            % (got, drawn, stalled, self.thin_radius))
                break
        logger.info(f"anchored {got} pre-trained positives from {drawn} draws, "
                    f"buffer {self.buffer_sizes()[0]}, unc obs {self.unc.n_obs}")
        if got < a.ft_min_dataset_size:
            raise RuntimeError(
                "anchor kept %d positives, below ft_min_dataset_size %d: the loop would run to "
                "completion without ever training. thin_radius %.4f is at or above the packing "
                "radius of the feature space (median pairwise distance %.4f)."
                % (got, a.ft_min_dataset_size, self.thin_radius, self.dom.scale))

    # ------------------------------------------------------------ training

    def anchor_term(self):
        """Flow matching on distillation pairs, which holds the few-step map on the data
        manifold while the drifting loss moves it."""
        a = self.a
        if self.anchor_pool is None or a.anchor_weight <= 0:
            return None
        base = self.dom.base
        idx = torch.randint(0, len(self.anchor_pool), (a.anchor_batch,)).tolist()
        ax0 = DDGraph.collate([self.anchor_pool[i][0] for i in idx]).to(self.dev)
        ax1 = DDGraph.collate([self.anchor_pool[i][1] for i in idx]).to(self.dev)
        at = torch.rand(len(ax1), device=self.dev).pow(a.distill_t_power)
        j = int(a.distill_t_zero_frac * len(ax1))
        if j > 0:
            at[:j] = 0.0
        axt = base.scheduler.alpha(ax1, at) * ax1 + base.scheduler.beta(ax1, at) * ax0
        return base.train_loss(ax1, xt=axt, t=at).mean()

    def n_gen_for(self, k):
        return self.a.n_gen

    def flatten(self, x):
        n, m_upper = batch_shape(x)
        return flatten_batch(x, n, m_upper)

    def slices(self, x):
        n, m_upper = batch_shape(x)
        return block_slices(n, m_upper)

    def flow_loss(self, k):
        """Flow matching on positives of atom count k, the loss of adm.utils.train_coupled on
        graphs. The targets are the hard decoded designs, as in the distillation and the
        anchor. Each batch of positives is paired with prior draws of the same atom count by an
        exact assignment on the block-normalized vectors, so every verified design keeps equal
        mass and the paired paths are close to straight. The time is drawn as in the
        distillation, so the few-step heads are the ones trained. Rejections are not used."""
        a = self.a
        base = self.dom.base
        items = self.draw_items(self.pos_by_n, k, a.n_pos)
        if items is None:
            return None
        n = len(items)
        cls = type(items[0])
        n_atoms = torch.full((n,), int(k), dtype=torch.long, device=self.dev)
        x0, kw = base.sample_p0(n, n_atoms=n_atoms)
        x0, _ = base.preprocess(x0, **kw)

        with torch.no_grad():
            x1 = project_target(cls.collate(items).to(self.dev))
            sl = self.slices(x1)
            v0, v1 = self.flatten(x0), self.flatten(x1)
            w = block_rms(torch.cat([v0, v1], 0), sl)
            cost = torch.cdist(apply_block_scale(v0, sl, w),
                               apply_block_scale(v1, sl, w)).pow(2).cpu().numpy()
        _, col = linear_sum_assignment(cost)
        x1 = project_target(cls.collate([items[int(j)] for j in col]).to(self.dev))

        t = torch.rand(n, device=self.dev).pow(a.distill_t_power)
        j = int(a.distill_t_zero_frac * n)
        if j > 0:
            t[:j] = 0.0
        xt = base.scheduler.alpha(x1, t) * x1 + base.scheduler.beta(x1, t) * x0
        return base.train_loss(x1, xt=xt, t=t).mean()

    def generated_loss(self, k, gamma, alpha):
        """The generated samples of one atom count are pulled to the positives and, at count
        ratio gamma, pushed from the rejections. The pull is the drifting loss, or for Priming
        the optimal transport surrogate with a second draw and the rejections as the repelling
        set. The field is evaluated on n_field generated samples of which the first n_gen carry
        the gradient, so a small batch does not set the noise floor of the field."""
        a = self.a
        n_gen = self.n_gen_for(k)
        n_field = max(n_gen, a.n_field)
        c_n = int(round(n_field * gamma / (1.0 - gamma))) if gamma > 0 else 0
        pos = self.draw_bucket(self.pos_by_n, k, a.n_pos)
        if pos is None:
            return None
        neg = self.draw_bucket(self.neg_by_n, k, c_n) if c_n else None

        n_all = torch.full((n_field,), int(k), dtype=torch.long, device=self.dev)
        gen, _ = self.sample_nfe(n_gen, a.expand_nfe, alpha=alpha, n_atoms=n_all[:n_gen], grad=True)
        extra = None
        if a.consolidation == "drift" and n_field > n_gen:
            extra, _ = self.sample_nfe(n_field - n_gen, a.expand_nfe, alpha=alpha,
                                       n_atoms=n_all[:n_field - n_gen])

        sl = self.slices(gen)
        v_gen = self.flatten(gen)
        with torch.no_grad():
            v_pos = self.flatten(pos)
            v_neg = None if neg is None else self.flatten(neg)
            v_extra = None if extra is None else self.flatten(extra)
            w = block_rms(torch.cat([v_gen.detach(), v_pos], 0), sl)
        z_gen = apply_block_scale(v_gen, sl, w)
        z_pos = apply_block_scale(v_pos, sl, w)
        z_neg = None if v_neg is None else apply_block_scale(v_neg, sl, w)

        if a.consolidation == "priming":
            with torch.no_grad():
                push, _ = self.sample_nfe(n_field, a.expand_nfe, alpha=alpha, n_atoms=n_all)
                z_push = apply_block_scale(self.flatten(push), sl, w)
            loss, info = priming_loss(z_gen, z_pos, z_push, z_neg,
                                      eps=a.ot_eps, iters=a.ot_iters)
            self.wstat = (float(info["scale"]), float(info["gamma"]), 0.0)
            return loss

        z_field = z_gen if v_extra is None else torch.cat(
            [z_gen, apply_block_scale(v_extra, sl, w)], 0)
        d_loss, info = drift_loss(
            z_field.unsqueeze(0), z_pos.unsqueeze(0),
            None if z_neg is None else z_neg.unsqueeze(0),
            R_list=self.R_list, step=a.drift_step,
            force_cap=None if a.force_cap <= 0 else a.force_cap,
            pull_marginal=not a.no_marginal, n_grad=n_gen,
        )
        self.wstat = (float(info["scale"]), float(info["gamma"]), float(info["force_rms"]))
        return a.drift_weight * d_loss.mean()

    def train_step(self, gamma):
        """One consolidation step on one atom count, the count drawn in proportion to its share
        of the buffer. The anchor joins through its gradient, scaled to anchor_weight times the
        norm of the consolidation gradient, so it holds the few-step map without competing with
        the consolidation whatever the scale of the two losses. A step whose gradient is not
        finite is skipped and counted."""
        a = self.a
        k = self.pick_bucket()
        if k is None:
            return None
        if a.consolidation == "flow":
            loss = self.flow_loss(k)
        else:
            loss = self.generated_loss(k, gamma, 1.0 / (1.0 - gamma))
        if loss is None:
            return None

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        at_loss = self.anchor_term()
        if at_loss is not None:
            main = [None if p.grad is None else p.grad.detach().clone() for p in self.params]
            self.opt.zero_grad(set_to_none=True)
            at_loss.backward()
            n_main = float(torch.sqrt(sum(g.pow(2).sum() for g in main if g is not None)))
            n_anchor = float(torch.sqrt(sum(p.grad.pow(2).sum() for p in self.params
                                            if p.grad is not None)))
            w = a.anchor_weight * n_main / max(n_anchor, 1e-12)
            for p, g in zip(self.params, main):
                if g is None and p.grad is None:
                    continue
                p.grad = w * p.grad if g is None else (g if p.grad is None else g + w * p.grad)
            self.anchor_val = float(at_loss)
            self.gstat = (n_main, n_anchor)
        gn = torch.nn.utils.clip_grad_norm_(self.params, 2.0)
        if not bool(torch.isfinite(gn)):
            self.opt.zero_grad(set_to_none=True)
            self.skipped += 1
            return None
        self.opt.step()
        return float(loss)

    def save(self, path):
        torch.save({"vf": self.gen.vf.state_dict(),
                    "film": self.gen.film.state_dict(),
                    "args": vars(self.a),
                    "unc": self.unc.state(),
                    "n_queries": self.n_queries,
                    "n_accepted": self.n_accepted}, path)

    def load(self, path):
        """Generator weights only. The posterior of the run that wrote the checkpoint describes
        that run's queries, so a new run starts its own from the anchors."""
        blob = torch.load(path, map_location=self.dev, weights_only=False)
        self.gen.vf.load_state_dict(blob["vf"])
        self.gen.film.load_state_dict(blob["film"])

    # -------------------------------------------------------- distillation

    def teacher_model(self):
        return QM9BaseModel(device=self.dev)

    def build_distill_pool(self, logger):
        """Pairs of prior draw and teacher sample at num_steps. A pool cached at
        distill_pool_cache is loaded and extended when it holds fewer than distill_pool pairs."""
        a = self.a
        cache = Path(a.distill_pool_cache) if a.distill_pool_cache else None
        pool = []
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            if cache.exists():
                pool = torch.load(cache, weights_only=False)
                logger.info("loaded %d cached pairs from %s" % (len(pool), cache))
                if len(pool) >= a.distill_pool:
                    return pool[:a.distill_pool]

        def save():
            part = cache.with_name(cache.name + ".part")
            torch.save(pool, part)
            part.replace(cache)

        teacher = self.teacher_model()
        teacher.model.eval()
        for p in teacher.model.parameters():
            p.requires_grad_(False)
        env_t = construct_env(teacher, DummyReward(), a.num_steps)
        torch.manual_seed(a.seed + len(pool))

        every = max(1, a.distill_pool // 20)
        t0, first, last = time.perf_counter(), len(pool), len(pool)
        while len(pool) < a.distill_pool:
            with torch.no_grad():
                s = env_t.sample(a.distill_pool_batch, pbar=False)
            x0 = s.trajectory[0].to("cpu")
            x1 = project_target(s.latent.to(self.dev)).to("cpu")
            for i in range(len(x1)):
                pool.append((x0[i], x1[i]))
            if len(pool) - last >= every:
                last = len(pool)
                el = time.perf_counter() - t0
                logger.info("pool %d/%d  %.0fs  eta %.0fs"
                            % (len(pool), a.distill_pool, el,
                               el * (a.distill_pool - len(pool)) / max(len(pool) - first, 1)))
                if cache is not None:
                    save()

        del teacher, env_t
        torch.cuda.empty_cache()
        pool = pool[:a.distill_pool]
        if cache is not None:
            save()
            logger.info("cached %d pairs to %s" % (len(pool), cache))
        return pool

    def distill_loss(self, base, x1, xt, t):
        w = base.model.total_loss_weights
        old = float(w["a"])
        w["a"] = self.a.distill_w_a
        try:
            return base.train_loss(x1, xt=xt, t=t)
        finally:
            w["a"] = old

    def distill(self, logger):
        a = self.a
        base = self.dom.base
        pool = self.build_distill_pool(logger)
        nval = int(a.distill_val_frac * len(pool))
        val, train = pool[:nval], pool[nval:]
        n = len(train)
        nfes = [int(k) for k in a.distill_nfe_eval.split(",")]
        logger.info("distill pool: %d train, %d held out" % (n, len(val)))
        logger.info("loss weights: %s" % dict(base.model.total_loss_weights))

        def batch_at(src, idx, t_zero):
            x0 = DDGraph.collate([src[i][0] for i in idx]).to(self.dev)
            x1 = DDGraph.collate([src[i][1] for i in idx]).to(self.dev)
            t = torch.rand(len(x1), device=self.dev).pow(a.distill_t_power)
            k = int(t_zero * len(x1))
            if k > 0:
                t[:k] = 0.0
            alpha = base.scheduler.alpha(x1, t)
            beta = base.scheduler.beta(x1, t)
            return x1, alpha * x1 + beta * x0, t, k

        best, bad, ck = float("inf"), 0, a.dir / "checkpoints"
        run, run0, seen, t_start = 0.0, 0.0, 0, time.perf_counter()
        for step in range(a.distill_steps):
            idx = torch.randint(0, n, (a.distill_batch,)).tolist()
            x1, xt, t, k = batch_at(train, idx, a.distill_t_zero_frac)
            per = self.distill_loss(base, x1, xt, t)
            loss = per.mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params, 2.0)
            self.opt.step()

            run += float(loss)
            run0 += float(per[:k].mean()) if k > 0 else 0.0
            seen += 1

            if (step + 1) % a.distill_eval_every:
                continue

            vl = 0.0
            nvb = max(1, a.distill_val_batches)
            with torch.no_grad():
                for j in range(nvb):
                    vi = list(range((j * a.distill_batch) % len(val),
                                    (j * a.distill_batch) % len(val) + a.distill_batch))
                    vi = [i % len(val) for i in vi]
                    vx1, vxt, vt, _ = batch_at(val, vi, 1.0)
                    vl += float(base.train_loss(vx1, xt=vxt, t=vt).mean())
            vl /= nvb

            d = self.distill_diagnostics(val)
            parts = []
            for f in nfes:
                m = self.eval_metrics(1.0, f)
                parts.append("nfe%d[val %.3f cov0.2 %.0f vendi %.1f]"
                             % (f, m["val"], m["cov0.2"], m["vendi"]))
            logger.info(
                "(distill=%06d) loss: %.4f, loss_t0: %.4f, val_t0: %.4f, s: %.0f, "
                "err_a: %.4f, err_e: %.4f, coord_rmse: %.4f, %s"
                % (step + 1, run / seen, run0 / seen, vl, time.perf_counter() - t_start,
                   d["err_a"], d["err_e"], d["coord_rmse"], " ".join(parts)))
            run, run0, seen = 0.0, 0.0, 0

            if vl < best - a.distill_min_delta:
                best, bad = vl, 0
                self.save(ck / "distilled.pt")
                logger.info("  new best val_t0 %.4f, checkpoint saved" % best)
            else:
                bad += 1
                if bad >= a.distill_patience:
                    logger.info("  early stop: val_t0 has not improved in %d evals "
                                "(best %.4f)" % (bad, best))
                    break

        if (ck / "distilled.pt").exists():
            self.load(ck / "distilled.pt")
            logger.info("restored best distilled checkpoint")

    def distill_diagnostics(self, pairs, n=512):
        err = {"a": 0, "c": 0, "e": 0}
        tot = {"a": 0, "c": 0, "e": 0}
        allc, nmol, sse, ncoord = 0, 0, 0.0, 0
        for i in range(0, min(n, len(pairs)), 64):
            chunk = pairs[i:i + 64]
            x0 = DDGraph.collate([p[0] for p in chunk]).to(self.dev)
            x1 = DDGraph.collate([p[1] for p in chunk]).to(self.dev)
            kw = {"n_atoms": x0.graph.batch_num_nodes()}
            with torch.no_grad():
                pred, _ = self.gen.forward(len(x0), alpha=1.0, prior=(x0, kw))

            ue = x1.ue_mask
            bad_a = pred.graph.ndata["a_t"].argmax(-1) != x1.graph.ndata["a_t"].argmax(-1)
            bad_c = pred.graph.ndata["c_t"].argmax(-1) != x1.graph.ndata["c_t"].argmax(-1)
            bad_e = pred.graph.edata["e_t"][ue].argmax(-1) != x1.graph.edata["e_t"][ue].argmax(-1)
            err["a"] += int(bad_a.sum()); tot["a"] += len(bad_a)
            err["c"] += int(bad_c.sum()); tot["c"] += len(bad_c)
            err["e"] += int(bad_e.sum()); tot["e"] += len(bad_e)

            B = len(x1)
            e = torch.zeros(B, device=self.dev)
            e.index_add_(0, x1.n_idx, bad_a.float())
            e.index_add_(0, x1.n_idx, bad_c.float())
            e.index_add_(0, x1.e_idx[ue], bad_e.float())
            allc += int((e == 0).sum()); nmol += B

            d = pred.graph.ndata["x_t"] - x1.graph.ndata["x_t"]
            sse += float(d.pow(2).sum()); ncoord += d.numel()

        return {"err_a": err["a"] / max(tot["a"], 1),
                "err_c": err["c"] / max(tot["c"], 1),
                "err_e": err["e"] / max(tot["e"], 1),
                "all_correct": allc / max(nmol, 1),
                "coord_rmse": (sse / max(ncoord, 1)) ** 0.5}

    def one_nfe_diagnostics(self, n=256):
        """Atom-type support of the 1-NFE head. Collapse shows up here first."""
        with torch.no_grad():
            out, _ = self.gen.forward(n, alpha=1.0)
        a = out.graph.ndata["a_t"]
        hist = torch.bincount(a.argmax(-1), minlength=a.shape[-1])
        return {"atom_types_used": int((hist > 0).sum()), "atom_hist": hist.tolist()}

    # ---------------------------------------------------------------- loop

    def eval_metrics(self, alpha, nfe):
        a = self.a
        mols, n_total, n_valid, drawn = [], 0, 0, 0
        while n_valid < a.eval_valid and drawn < a.eval_max_samples:
            b = min(a.eval_batch_size, a.eval_max_samples - drawn)
            g, _ = self.sample_nfe(b, nfe, alpha)
            n, ok = self.dom.valid_mols(g)
            n_total += n
            n_valid += len(ok)
            mols += ok
            drawn += b
        return self.dom.metrics_from_mols(mols[:a.eval_valid], n_total, n_valid,
                                          new_centers=self.new_centers)

    def run(self, logger):
        a = self.a
        ck = a.dir / "checkpoints"
        ck.mkdir(parents=True, exist_ok=True)
        logger.info(f"feature dim {self.dom.dim}, scale {self.dom.scale:.4f}, "
                    f"lengthscale {self.dom.scale * a.lengthscale_base:.4f}, "
                    f"probe select {int(a.probe_select)}, gamma_max {a.gamma_max}, "
                    f"uncertainty {int(not a.no_uncertainty)}")
        if a.load is not None:
            self.load(Path(a.load))
            logger.info(f"loaded {a.load}")

        if a.distill_steps > 0:
            logger.info("1-NFE before distillation: %s" % self.one_nfe_diagnostics())
            self.distill(logger)
            logger.info("1-NFE after distillation: %s" % self.one_nfe_diagnostics())

        if a.n_anchor > 0:
            self.anchor_buffer(logger)

        if a.anchor_weight > 0 and a.distill_pool_cache:
            self.anchor_pool = torch.load(a.distill_pool_cache, weights_only=False)
            logger.info("anchor pool: %d distillation pairs" % len(self.anchor_pool))

        self.save(ck / "pretrained.pt")

        guided = not a.no_uncertainty
        self.query_smiles = []
        for i in range(a.num_iters):
            t0 = time.perf_counter()
            s = self.sample(a.samples_per_iter, alpha=1.0, guided=guided)
            y = self.dom.verify(s.sample, s.kwargs)

            with torch.no_grad():
                f = self.dom.features(s.latent.to(self.dev), **s.kwargs)
            self.store(s, y.cpu(), f)
            _, qm = self.dom.valid_mols(s.sample)
            self.query_smiles.append([Chem.MolToSmiles(m) for m in qm])
            self.n_queries += len(y)
            self.n_accepted += int(y.sum())
            if guided:
                self.unc.update(f, y.float())

            loss = 0.0
            n_pos_now = self.buffer_sizes()[0]
            if n_pos_now < a.ft_min_dataset_size:
                if i % 10 == 0:
                    logger.info("  no training: n_pos %d < ft_min_dataset_size %d"
                                % (n_pos_now, a.ft_min_dataset_size))
            else:
                for _ in range(a.ft_steps):
                    g = float(torch.rand(1).item()) * a.gamma_max
                    r = self.train_step(g)
                    if r is not None:
                        loss = r

            self.save(ck / "last.pt")
            with open(a.dir / "queries.pkl", "wb") as fq:
                pickle.dump(self.query_smiles, fq)
            if a.ckpt_every > 0 and i % a.ckpt_every == 0:
                self.save(ck / f"ckpt_{i}.pt")

            n_pos, n_neg = self.buffer_sizes()
            msg = (f"(iter={i:05d}) loss: {loss:.4f}, "
                   f"probe_valid: {float(y.float().mean()):.4f}, "
                   f"guided: {int(guided)}, "
                   f"n_pos: {n_pos}, n_neg: {n_neg}, "
                   f"n_queries: {self.n_queries}, n_accepted: {self.n_accepted}, "
                   f"dscale: {self.wstat[0]:.4f}, dgamma: {self.wstat[1]:.4f}, "
                   f"force_rms: {self.wstat[2]:.4f}, "
                   f"anchor: {self.anchor_val:.4f}, "
                   f"skipped: {self.skipped}, "
                   f"gnorm: {self.gstat[0]:.4f}, gnorm_anchor: {self.gstat[1]:.4f}, "
                   f"travel: {self.probe_rec.get('travel', 0.0):.4f}, "
                   f"at_seed: {self.probe_rec.get('at_seed', 1.0):.4f}, "
                   f"s: {time.perf_counter() - t0:.1f}")
            if i % a.eval_every == 0:
                m = self.eval_metrics(a.alpha_eval, a.expand_nfe)
                msg += ", " + ", ".join(f"{k}: {v:.4f}" for k, v in m.items())
                m1 = self.eval_metrics(a.alpha_eval, 1)
                msg += ", " + ", ".join(f"nfe1_{k}: {v:.4f}" for k, v in m1.items())
            logger.info(msg)


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--load", type=str, default=None)

    # loop
    p.add_argument("--num_iters", type=int, default=200)
    p.add_argument("--samples_per_iter", type=int, default=64)
    p.add_argument("--num_steps", type=int, default=100)
    p.add_argument("--ft_steps", type=int, default=50)
    p.add_argument("--ft_min_dataset_size", type=int, default=512)
    p.add_argument("--n_anchor", type=int, default=512)
    p.add_argument("--expand_nfe", type=int, default=4)
    p.add_argument("--query_nfe", type=int, default=4)

    # drifting update
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--n_gen", type=int, default=16)
    p.add_argument("--n_field", type=int, default=128)
    p.add_argument("--n_pos", type=int, default=64)
    p.add_argument("--R_list", type=str, default="0.25,0.5,1.0")
    p.add_argument("--drift_step", type=float, default=0.05)
    p.add_argument("--drift_weight", type=float, default=1.0)
    p.add_argument("--gamma_max", type=float, default=0.5)
    p.add_argument("--alpha_eval", type=float, default=1.0)
    p.add_argument("--trainable", type=str, default="both", choices=["both", "vf", "film"])
    p.add_argument("--force_cap", type=float, default=1.0)
    p.add_argument("--no_marginal", action="store_true")

    p.add_argument("--consolidation", type=str, default="drift",
                   choices=["drift", "priming", "flow"])
    p.add_argument("--ot_eps", type=float, default=0.05)
    p.add_argument("--ot_iters", type=int, default=50)

    # distillation anchor, holds the few-step map on the data manifold
    p.add_argument("--anchor_weight", type=float, default=0.5)
    p.add_argument("--anchor_batch", type=int, default=16)
    p.add_argument("--distill_pool_cache", type=str, default=None)
    p.add_argument("--anchor_max_draws", type=int, default=20000)
    p.add_argument("--anchor_stall_batches", type=int, default=25)

    # buffer
    p.add_argument("--thin_radius", type=float, default=0.25)

    # feature space and posterior
    p.add_argument("--feat_timestep", type=float, default=0.9)
    p.add_argument("--feature_scale", type=float, default=-1.0)
    p.add_argument("--scale_samples", type=int, default=512)
    p.add_argument("--lengthscale_base", type=float, default=1.41)
    p.add_argument("--levels", type=str, default="1.729,1.266,0.956,0.717,0.476,0.176")
    p.add_argument("--gp_noise", type=float, default=math.log(2.0))
    p.add_argument("--no_uncertainty", action="store_true")

    # probe
    p.add_argument("--probe_steps", type=int, default=20)
    p.add_argument("--probe_step", type=float, default=0.05)
    p.add_argument("--probe_seed_h", type=float, default=0.5)
    p.add_argument("--probe_h_max", type=float, default=1.0)
    p.add_argument("--probe_h_min", type=float, default=0.1)
    p.add_argument("--probe_select", action="store_true")
    p.add_argument("--probe_chunk", type=int, default=32)
    p.add_argument("--probe_groups", type=int, default=1)

    # verifier
    p.add_argument("--mol_geometry_opt", type=str, default="mmff")

    # distillation stage, skipped when distill_steps is 0
    p.add_argument("--distill_steps", type=int, default=0)
    p.add_argument("--distill_pool", type=int, default=20000)
    p.add_argument("--distill_batch", type=int, default=64)
    p.add_argument("--distill_pool_batch", type=int, default=512)
    p.add_argument("--distill_t_power", type=float, default=2.0)
    p.add_argument("--distill_t_zero_frac", type=float, default=0.25)
    p.add_argument("--distill_eval_every", type=int, default=1000)
    p.add_argument("--distill_val_frac", type=float, default=0.05)
    p.add_argument("--distill_val_batches", type=int, default=60)
    p.add_argument("--distill_min_delta", type=float, default=0.002)
    p.add_argument("--distill_patience", type=int, default=10)
    p.add_argument("--distill_nfe_eval", type=str, default="1,2,4,8")
    p.add_argument("--distill_w_a", type=float, default=2.0)

    # eval
    p.add_argument("--eval_valid", type=int, default=200)
    p.add_argument("--eval_max_samples", type=int, default=2000)
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--eval_every", type=int, default=20)
    p.add_argument("--ckpt_every", type=int, default=50)
    p.add_argument("--ref_pool", type=str, default=None)
    p.add_argument("--ref_cache", type=str, default=None)
    p.add_argument("--ref_n", type=int, default=20000)
    p.add_argument("--ref_radius", type=float, default=0.6)
    return p


def main():
    a = build_parser().parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)
    (a.dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(a.dir / "args.yaml", "w") as f:
        yaml.safe_dump({k: (str(v) if isinstance(v, Path) else v)
                        for k, v in vars(a).items()}, f)
    logger = setup_logger(a.dir, a.verbose)
    logger.info(f"device={dev}")
    FlowLoop(a, dev).run(logger)


if __name__ == "__main__":
    main()