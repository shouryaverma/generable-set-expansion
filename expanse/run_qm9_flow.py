import argparse
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from diffusiongym import construct_env
from diffusiongym.rewards import DummyReward
from diffusiongym.molecules import DDGraph, QM9BaseModel
from adm.inf_methods.dps import RewardGradient
from expanse.core import drift_loss
from expanse.core_qm9 import QM9Domain
from expanse.core_qm9 import QM9DriftGenerator
from expanse.core import VerifierPosterior
from expanse.core_qm9 import frontier_probe_qm9
from expanse.core_qm9 import (apply_block_scale, batch_shape, block_rms,
                             block_slices, flatten_batch, project_target)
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


class NoveltyReward:
    def __init__(self, dom, loop, unc, li, h, lam, sigma):
        self.dom, self.loop, self.unc, self.li = dom, loop, unc, li
        self.h, self.lam, self.sigma = float(h), float(lam), float(sigma)

    def __call__(self, sample, latent, **kwargs):
        f = self.dom.features(latent, **kwargs)
        ok = torch.ones(len(f), dtype=torch.bool, device=f.device)

        buf = self.loop.pos_f
        if len(buf) == 0:
            r = torch.zeros(len(f), device=f.device)
        else:
            d = torch.cdist(f, buf).min(dim=1).values
            u = d / self.sigma
            r = u * torch.exp(-0.5 * u * u)

        if self.lam > 0 and self.unc.n_obs > 0:
            p = self.unc.mean(f, self.li).clamp(0.0, 1.0)
            pen = ((self.h - p).clamp_min(0.0) / max(self.h, 1e-6)) ** 2
            r = r - self.lam * pen
        return r, ok

class NormalizedRewardGradient(RewardGradient):
    def __init__(self, env, reward, target_norm):
        super().__init__(env, reward)
        self.target_norm = float(target_norm)

    def forward(self, xt, t, **kwargs):
        g = super().forward(xt, t, **kwargs)
        with torch.no_grad():
            rms = (g * g).aggregate("mean").mean().clamp_min(1e-12).sqrt()
            scale = min(self.target_norm / float(rms), 1.0) if float(rms) > 0 else 0.0
        return g * scale

class _ProbeSample:
    def __init__(self, out, kw):
        self.sample = out
        self.latent = out
        self.kwargs = kw

class FlowLoop:
    def __init__(self, a, dev):
        self.a, self.dev = a, dev
        self.dom = QM9Domain(dev, feat_timestep=a.feat_timestep,
                             geometry_opt=a.mol_geometry_opt,
                             cluster_tau=a.cluster_tau)
        self.gen = QM9DriftGenerator(self.dom.base)
        self.params = self.gen.trainable_parameters(a.trainable)
        self.opt = torch.optim.AdamW(self.params, lr=a.lr, weight_decay=0.0)
        self.env = construct_env(self.dom.base, DummyReward(), a.num_steps,
                                 reward_scale=a.dps_weight)

        s = a.feature_scale
        if s <= 0:
            s = self.dom.feature_scale(n=a.scale_samples,
                                       batch_size=a.eval_batch_size,
                                       num_steps=a.num_steps)
        self.dom.scale = s
        levels = tuple(s * float(h) for h in a.levels.split(","))
        self.unc = VerifierPosterior(
            in_dim=self.dom.dim, n_features=a.rff_features,
            lengthscale=s * a.lengthscale_base, noise=a.gp_noise,
            levels=levels, device=dev, seed=a.seed,
        )
        self.li = self.unc.level_index(s * a.probe_h)

        self.pos_by_n = {}
        self.neg_by_n = {}
        self.pos_f = torch.zeros(0, self.dom.dim, device=dev)
        self.cov_f = torch.zeros(0, self.dom.dim, device=dev)
        self.cov_ptr = 0
        self.thin_radius = s * a.thin_radius
        self.n_queries = 0
        self.n_accepted = 0
        self.R_list = tuple(float(r) for r in a.R_list.split(","))
        self.wstat = (0.0, 0.0, 0.0)
        self.clip_frac = 0.0
        self.n_cov_used = 0
        self.anchor_pool = None
        self.new_centers = []
        self.probe_reach = 0.0
        if a.ref_pool:
            n_ref = self.dom.build_reference(a.ref_pool, n=a.ref_n,
                                             radius=a.ref_radius, cache=a.ref_cache)
            self.ref_size = n_ref
        else:
            self.ref_size = 0

    def sample(self, n, alpha=1.0, guided=False, n_atoms=None):
        a = self.a
        plain = (not guided) or a.probe_steps < 0
        if n_atoms is None and not plain:
            # The probe flattens a batch, so a round's probes share one atom count. It is drawn
            # from the model's size distribution, so over a run the probe queries the same
            # sizes as the model's own samples.
            na = int(self.dom.sample_n_atoms(1).reshape(-1)[0])
            n_atoms = torch.full((n,), na, dtype=torch.long, device=self.dev)
        if plain:
            if a.query_nfe > 0:
                x0, kw = self.gen.sample_prior(n, n_atoms=n_atoms)
                self.gen._set_film(alpha, x0.n_idx, self.dev)
                try:
                    with torch.no_grad():
                        out = self.base_forward_nfe(x0, kw, a.query_nfe, alpha)
                finally:
                    self.gen._clear_film()
                return _ProbeSample(out, kw)
            self.gen._set_film(alpha, torch.zeros(1, dtype=torch.long), self.dev)
            try:
                kw = {} if n_atoms is None else {"n_atoms": n_atoms}
                with torch.no_grad():
                    s = self.env.sample(n, pbar=False, **kw)
            finally:
                self.gen._clear_film()
            return s

        rec = {}
        xq, kw = frontier_probe_qm9(
            self, n, a.probe_steps, a.probe_step, a.probe_seed_h,
            beta=a.probe_beta, h_max=a.probe_h_max, h_min=a.probe_h_min,
            anchor_n=a.n_anchor, alpha=alpha, n_atoms=n_atoms, record=rec,
        )
        self.probe_reach = float(rec.get("reach", 0.0))
        self.gen._set_film(alpha, xq.n_idx, self.dev)
        try:
            with torch.no_grad():
                out = self.base_forward_nfe(xq, kw, a.expand_nfe, alpha)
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
    
    def store_one(self, g, y, f=None):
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

    def update_covered(self):
        """Snapshot accepted features older than the current lag as 'already covered'."""
        n = len(self.pos_f)
        lag = self.a.covered_lag
        if n - self.cov_ptr <= lag:
            return
        take = n - lag
        self.cov_f = self.pos_f[:take].detach().clone()
        self.cov_ptr = take
        
    def pick_bucket(self):
        keys = [k for k, v in self.pos_by_n.items() if v]
        if not keys:
            return None
        sizes = torch.tensor([float(len(self.pos_by_n[k])) for k in keys])
        return keys[int(torch.multinomial(sizes / sizes.sum(), 1).item())]

    def draw_bucket(self, buf, k, count):
        items = buf.get(k) or []
        if not items or count <= 0:
            return None
        idx = torch.randint(0, len(items), (count,)).tolist()
        return type(items[0]).collate([items[i] for i in idx]).to(self.dev)
    
    def draw_batch(self, buf, count):
        keys = [k for k, v in buf.items() if v]
        if not keys or count <= 0:
            return None
        sizes = torch.tensor([float(len(buf[k])) for k in keys])
        picks = torch.multinomial(sizes / sizes.sum(), count, replacement=True)
        items = []
        for i in picks.tolist():
            k = keys[i]
            j = int(torch.randint(0, len(buf[k]), (1,)).item())
            items.append(buf[k][j])
        return type(items[0]).collate(items).to(self.dev)

    def buffer_sizes(self):
        return (sum(len(v) for v in self.pos_by_n.values()),
                sum(len(v) for v in self.neg_by_n.values()))

    def train_step(self, gamma):
        a = self.a
        base = self.dom.base
        alpha = 1.0 / (1.0 - gamma)

        def anchor_term():
            if self.anchor_pool is None or a.anchor_weight <= 0:
                return None
            idx = torch.randint(0, len(self.anchor_pool), (a.anchor_batch,)).tolist()
            ax0 = DDGraph.collate([self.anchor_pool[i][0] for i in idx]).to(self.dev)
            ax1 = DDGraph.collate([self.anchor_pool[i][1] for i in idx]).to(self.dev)
            at = torch.rand(len(ax1), device=self.dev).pow(a.distill_t_power)
            j = int(a.distill_t_zero_frac * len(ax1))
            if j > 0:
                at[:j] = 0.0
            axt = base.scheduler.alpha(ax1, at) * ax1 + base.scheduler.beta(ax1, at) * ax0
            return base.train_loss(ax1, xt=axt, t=at).mean()

        if a.uniform_weights:
            pos = (self.draw_batch_fps(a.n_pos) if a.pos_farthest
                   else self.draw_batch(self.pos_by_n, a.n_pos))
            if pos is None:
                return None
            x1 = project_target(pos)
            x0 = x1.randn_like()
            t = torch.rand(len(x1), device=self.dev).pow(a.t_power)
            xt = base.scheduler.alpha(x1, t) * x1 + base.scheduler.beta(x1, t) * x0
            self.gen._set_film(1.0, x1.n_idx, self.dev)
            try:
                loss = base.train_loss(x1, xt=xt, t=t).mean()
            finally:
                self.gen._clear_film()
            self.wstat = (1.0, 1.0, 0.0)
        else:
            k = self.pick_bucket()
            if k is None:
                return None
            c_n = int(round(a.n_gen * gamma / (1.0 - gamma))) if gamma > 0 else 0
            pos = self.draw_bucket(self.pos_by_n, k, a.n_pos)
            if pos is None:
                return None
            neg = self.draw_bucket(self.neg_by_n, k, c_n) if c_n else None

            n_atoms = torch.full((a.n_gen,), int(k), dtype=torch.long, device=self.dev)
            gen, _ = self.sample_nfe(a.n_gen, a.expand_nfe, alpha=alpha,
                                     n_atoms=n_atoms, grad=True)

            nn_, m_upper = batch_shape(gen)
            sl = block_slices(nn_, m_upper)
            v_gen = flatten_batch(gen, nn_, m_upper)
            with torch.no_grad():
                v_pos = flatten_batch(pos, nn_, m_upper)
                v_neg = None if neg is None else flatten_batch(neg, nn_, m_upper)
                w = block_rms(torch.cat([v_gen.detach(), v_pos], 0), sl)
            z_gen = apply_block_scale(v_gen, sl, w)
            z_pos = apply_block_scale(v_pos, sl, w)
            z_neg = None if v_neg is None else apply_block_scale(v_neg, sl, w)
            self.n_cov_used = 0

            d_loss, info = drift_loss(
                z_gen.unsqueeze(0), z_pos.unsqueeze(0),
                None if z_neg is None else z_neg.unsqueeze(0),
                R_list=self.R_list, step=a.drift_step, tangent=False,
                force_cap=None if a.force_cap <= 0 else a.force_cap,
                pull_marginal=not a.no_marginal,
            )
            loss = a.drift_weight * d_loss.mean()
            self.wstat = (float(info["scale"]), float(info["gamma"]),
                          float(info["force_rms"]))

        at_loss = anchor_term()
        if at_loss is not None:
            loss = loss + a.anchor_weight * at_loss
            self.clip_frac = float(at_loss)

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 2.0)
        self.opt.step()
        return float(loss)

    def save(self, path):
        torch.save({"vf": self.gen.vf.state_dict(),
                    "film": self.gen.film.state_dict(),
                    "args": vars(self.a),
                    "unc": self.unc.state(),
                    "n_queries": self.n_queries,
                    "n_accepted": self.n_accepted}, path)
        
    def build_distill_pool(self, logger):
        a = self.a
        cache = Path(a.distill_pool_cache) if a.distill_pool_cache else None
        pool = []
        if cache is not None and cache.exists():
            pool = torch.load(cache, weights_only=False)
            logger.info("loaded %d cached pairs from %s" % (len(pool), cache))
            if len(pool) >= a.distill_pool:
                return pool[:a.distill_pool]

        teacher = QM9BaseModel(device=self.dev)
        teacher.model.eval()
        for p in teacher.model.parameters():
            p.requires_grad_(False)
        env_t = construct_env(teacher, DummyReward(), a.num_steps)

        t0, last = time.perf_counter(), len(pool)
        while len(pool) < a.distill_pool:
            with torch.no_grad():
                s = env_t.sample(a.distill_pool_batch, pbar=False)
            x0 = s.trajectory[0].to("cpu")
            x1 = project_target(s.latent.to(self.dev)).to("cpu")
            for i in range(len(x1)):
                pool.append((x0[i], x1[i]))
            if len(pool) - last >= 10000:
                last = len(pool)
                el = time.perf_counter() - t0
                logger.info("pool %d/%d  %.0fs  eta %.0fs"
                            % (len(pool), a.distill_pool, el,
                               el * (a.distill_pool - len(pool)) / max(len(pool), 1)))
                if cache is not None:
                    torch.save(pool, cache)

        del teacher, env_t
        torch.cuda.empty_cache()
        pool = pool[:a.distill_pool]
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(pool, cache)
            logger.info("cached %d pairs to %s" % (len(pool), cache))
        return pool
    
    def draw_batch_fps(self, count):
        keys = [k for k, v in self.pos_by_n.items() if v]
        if not keys or count <= 0 or not len(self.pos_f):
            return None
        idx_map = []
        for k in keys:
            for j in range(len(self.pos_by_n[k])):
                idx_map.append((k, j))
        n = min(len(idx_map), len(self.pos_f))
        if n <= count:
            picks = list(range(n))
        else:
            f = self.pos_f[:n]
            start = int(torch.randint(0, n, (1,)).item())
            picks = [start]
            d = torch.cdist(f, f[start:start + 1]).squeeze(-1)
            for _ in range(count - 1):
                nxt = int(d.argmax().item())
                picks.append(nxt)
                d = torch.minimum(d, torch.cdist(f, f[nxt:nxt + 1]).squeeze(-1))
        items = [self.pos_by_n[idx_map[i][0]][idx_map[i][1]] for i in picks]
        return type(items[0]).collate(items).to(self.dev)
    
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
    
    def load(self, path):
        blob = torch.load(path, map_location=self.dev)
        self.gen.vf.load_state_dict(blob["vf"])
        self.gen.film.load_state_dict(blob["film"])
        self.unc.load(blob["unc"])

    def run(self, logger):
        a = self.a
        ck = a.dir / "checkpoints"
        ck.mkdir(parents=True, exist_ok=True)
        logger.info(f"feature dim {self.dom.dim}, scale {self.dom.scale:.4f}, "
                    f"lengthscale {self.dom.scale * a.lengthscale_base:.4f}, "
                    f"level {self.li}")
        if a.load is not None:
            self.load(Path(a.load))
            logger.info(f"loaded {a.load}")

        if a.distill_steps > 0:
            logger.info("1-NFE before distillation: %s" % self.one_nfe_diagnostics())
            self.distill(logger)
            logger.info("1-NFE after distillation: %s" % self.one_nfe_diagnostics())

        if a.n_anchor > 0:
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
                    logger.info("anchor: %d/%d kept from %d drawn"
                                % (got, a.n_anchor, drawn))
                if stalled >= a.anchor_stall_batches:
                    logger.info("anchor: thinning saturated at %d points after %d "
                                "draws, %d consecutive batches kept nothing; "
                                "thin_radius %.4f is above the packing radius of "
                                "the feature space"
                                % (got, drawn, stalled, self.thin_radius))
                    break
            logger.info(f"anchored {got} pre-trained positives from {drawn} draws, "
                        f"buffer {self.buffer_sizes()[0]}, unc obs {self.unc.n_obs}")
            if got < a.ft_min_dataset_size:
                raise RuntimeError(
                    "anchor kept %d positives, below ft_min_dataset_size %d: the "
                    "loop would run to completion without ever training. "
                    "thin_radius %.4f is at or above the packing radius of the "
                    "feature space (median pairwise distance %.4f)."
                    % (got, a.ft_min_dataset_size, self.thin_radius, self.dom.scale))
            
        if a.anchor_weight > 0 and a.distill_pool_cache:
            self.anchor_pool = torch.load(a.distill_pool_cache, weights_only=False)
            logger.info("anchor pool: %d distillation pairs" % len(self.anchor_pool))

        self.save(ck / "pretrained.pt")

        for i in range(a.num_iters):
            t0 = time.perf_counter()
            guided = ((not a.no_uncertainty)
                      and (a.probe_steps >= 0
                           or self.buffer_sizes()[1] >= a.guidance_min_neg))
            s = self.sample(a.samples_per_iter, alpha=1.0, guided=guided)
            y = self.dom.verify(s.sample, s.kwargs)
            y_train = torch.ones_like(y.cpu()) if a.train_on_rejects else y.cpu()

            with torch.no_grad():
                f = self.dom.features(s.latent.to(self.dev), **s.kwargs)
            self.store(s, y_train, f)
            self.update_covered()
            self.n_queries += len(y)
            self.n_accepted += int(y.sum())

            if not a.no_uncertainty:
                self.unc.update(f, y.float())

            loss = 0.0
            n_pos_now = self.buffer_sizes()[0]
            probe_val = float(y.float().mean())
            if n_pos_now < a.ft_min_dataset_size:
                if i % 10 == 0:
                    logger.info("  no training: n_pos %d < ft_min_dataset_size %d"
                                % (n_pos_now, a.ft_min_dataset_size))
            elif probe_val < a.min_probe_valid:
                logger.info("  no training: probe_valid %.3f < min_probe_valid %.2f"
                            % (probe_val, a.min_probe_valid))
            else:
                for _ in range(a.ft_steps):
                    g = float(torch.rand(1).item()) * a.gamma_max
                    r = self.train_step(g)
                    if r is not None:
                        loss = r

            self.save(ck / "last.pt")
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
                   f"anchor: {self.clip_frac:.4f}, "
                   f"reach: {self.probe_reach:.1f}, "
                   f"s: {time.perf_counter() - t0:.1f}")
            if i % a.eval_every == 0:
                m = self.eval_metrics(a.alpha_eval, a.expand_nfe)
                msg += ", " + ", ".join(f"{k}: {v:.4f}" for k, v in m.items())
                m1 = self.eval_metrics(a.alpha_eval, 1)
                msg += ", " + ", ".join(f"nfe1_{k}: {v:.4f}" for k, v in m1.items())
            logger.info(msg)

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

    # drift update
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--n_gen", type=int, default=16)
    p.add_argument("--n_pos", type=int, default=64)
    p.add_argument("--R_list", type=str, default="0.25,0.5,1.0")
    p.add_argument("--drift_step", type=float, default=0.05)
    p.add_argument("--drift_weight", type=float, default=1.0)
    p.add_argument("--gamma_max", type=float, default=0.5)
    p.add_argument("--alpha_eval", type=float, default=1.0)
    p.add_argument("--trainable", type=str, default="both",
                   choices=["both", "vf", "film"])
    p.add_argument("--pos_farthest", action="store_true")
    p.add_argument("--covered_lag", type=int, default=512)
    p.add_argument("--covered_weight", type=float, default=1.0)
    p.add_argument("--n_covered", type=int, default=32)

    # distillation anchor, holds the few-step map on the data manifold
    p.add_argument("--anchor_weight", type=float, default=0.25)
    p.add_argument("--anchor_batch", type=int, default=16)
    p.add_argument("--distill_pool_cache", type=str, default=None)
    p.add_argument("--anchor_max_draws", type=int, default=20000)
    p.add_argument("--anchor_stall_batches", type=int, default=25)
    
    # buffer
    p.add_argument("--thin_radius", type=float, default=0.25)
    p.add_argument("--train_on_rejects", action="store_true")

    # feature space and posteriors
    p.add_argument("--feat_timestep", type=float, default=0.9)
    p.add_argument("--feature_scale", type=float, default=-1.0)
    p.add_argument("--scale_samples", type=int, default=512)
    p.add_argument("--rff_features", type=int, default=1024)
    p.add_argument("--lengthscale_base", type=float, default=1.41)
    p.add_argument("--levels", type=str,
                   default="1.729,1.266,0.956,0.717,0.476,0.176")
    p.add_argument("--probe_h", type=float, default=0.717)
    p.add_argument("--gp_noise", type=float, default=math.log(2.0))

    # acquisition: novelty ascent subject to predicted validity >= novelty_h
    p.add_argument("--dps_weight", type=float, default=10.0)
    p.add_argument("--dps_norm", type=float, default=0.08)
    p.add_argument("--guidance_min_obs", type=int, default=0)
    p.add_argument("--guidance_min_neg", type=int, default=64)
    p.add_argument("--novelty_h", type=float, default=0.7)
    p.add_argument("--novelty_lambda", type=float, default=4.0)

    # verifier and metrics
    p.add_argument("--mol_geometry_opt", type=str, default="mmff")
    p.add_argument("--cluster_tau", type=float, default=0.85)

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
    p.add_argument("--min_probe_valid", type=float, default=0.5)
    p.add_argument("--force_cap", type=float, default=1.0)

    # baselines
    p.add_argument("--uniform_weights", action="store_true")
    p.add_argument("--no_uncertainty", action="store_true")
    p.add_argument("--no_marginal", action="store_true")
    p.add_argument("--t_power", type=float, default=1.0)

    p.add_argument("--probe_steps", type=int, default=20)
    p.add_argument("--probe_step", type=float, default=0.05)
    p.add_argument("--probe_seed_h", type=float, default=0.5)
    p.add_argument("--probe_beta", type=float, default=0.0)
    p.add_argument("--probe_h_max", type=float, default=1.0)
    p.add_argument("--probe_h_min", type=float, default=0.1)
    p.add_argument("--query_nfe", type=int, default=0)
    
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