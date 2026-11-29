import argparse
import csv
import logging
import math
import time
from contextlib import contextmanager
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from expanse.core import drift_loss, priming_loss
from expanse.core import DriftGenerator
from expanse.core import frontier_probe
from expanse.core import (
    BASE_HALF, CELL, THRESH, auto_lengthscale, build_domain, build_grid,
    grid_bounds, score,
)
from expanse.core import VerifierPosterior

def setup_logger(folder, verbose):
    lg = logging.getLogger("drift")
    lg.setLevel(logging.DEBUG if verbose else logging.INFO)
    lg.propagate = False
    fmt = logging.Formatter("[%(asctime)s] (%(levelname)s) %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    lg.handlers.clear()
    lg.addHandler(ch)
    fh = logging.FileHandler(folder / "log.txt")
    fh.setFormatter(fmt)
    lg.addHandler(fh)
    return lg


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if s.dtype.is_floating_point:
                s.mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                s.copy_(v)

    @torch.no_grad()
    def reset(self, model):
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}


class DriftLoop:
    def __init__(self, args, device):
        self.a = args
        self.dev = device

        self.dom = build_domain(args, device)
        s = self.dom.scale

        self.gen = DriftGenerator(
            noise_dim=args.noise_dim, out_dim=self.dom.dim,
            hidden=args.hidden, depth=args.depth, steps=args.gen_steps,
        ).to(device)
        self.opt = torch.optim.AdamW(self.gen.parameters(), lr=args.lr, weight_decay=0.0)
        self.ema = EMA(self.gen, args.ema_decay)

        levels = tuple(s * float(h) for h in args.levels.split(","))
        ell = args.lengthscale if args.lengthscale > 0 else auto_lengthscale(self.dom)
        self.unc = VerifierPosterior(
            in_dim=self.dom.dim, n_features=args.rff_features, lengthscale=ell,
            noise=args.gp_noise, levels=levels, device=device, seed=args.seed,
        )
        self.h_max = s * args.probe_h_max
        self.h_min = s * args.probe_h_min
        self.seed_h = s * (args.probe_seed_h if args.probe_seed_h >= 0
                           else args.probe_h_max)
        self.r_seed_max = 0.0
        self.r_tau_max = 0.0
        self.probe_step = s * args.probe_step
        self.thin_radius = s * args.thin_radius

        if self.dom.dim == 2:
            self.X, self.Y = self.dom.X, self.dom.Y
            self.V, self.island, self.main = self.dom.V, self.dom.island, self.dom.main
            self.lo, self.hi, self.bins = self.dom.lo, self.dom.hi, self.dom.bins

        self.n_queries = 0
        self.n_accepted = 0

        self.archive = torch.zeros(0, self.dom.dim, device=device)
        self.n_hits = 0
        self.first_hit = -1
        self.mass_C = 0.0

        self.D_data = self.dom.pretrain_data(args.n_data, device, args.seed)
        self.D_pos = torch.zeros(0, self.dom.dim, device=device)
        self.D_neg = torch.zeros(0, self.dom.dim, device=device)
        # ActFlow's buffer starts empty: finetune_base_model only ever sees
        # verifier-accepted collected samples, never the pre-training data.
        if args.seed_buffer:
            self.add_positives(self.D_data)
        if args.seed_posterior:
            self.unc.update(self.D_data, torch.ones(len(self.D_data), device=device))
            self.n_queries += len(self.D_data)
            self.n_accepted += len(self.D_data)

        self.R_list = tuple(float(r) for r in args.R_list.split(","))

        self.heads = ["iteration", "eval", "query", "verify", "unc", "train", "visualize", "sample50k"]
        self.timing_path = args.dir / "timings.csv"
        with open(self.timing_path, "w", newline="") as f:
            csv.writer(f).writerow(self.heads)
        self._t = {}
        if args.consolidation == "priming" and args.noise_dim != self.dom.dim:
            raise ValueError("priming reconstructs in design space: set --noise_dim %d"
                             % self.dom.dim)
    @contextmanager
    def timer(self, name):
        t0 = time.perf_counter()
        yield
        self._t[name] = time.perf_counter() - t0

    @contextmanager
    def ema_weights(self):
        backup = {k: v.detach().clone() for k, v in self.gen.state_dict().items()}
        self.gen.load_state_dict(self.ema.shadow)
        try:
            yield
        finally:
            self.gen.load_state_dict(backup)

    def flush(self, i):
        with open(self.timing_path, "a", newline="") as f:
            csv.writer(f).writerow([i] + [self._t.get(h, 0.0) for h in self.heads[1:]])
        self._t = {}

    def _thin(self, x, buf):
        r = self.thin_radius
        if r <= 0 or len(x) == 0:
            return x
        keep, cur = [], buf
        for i in range(len(x)):
            if len(cur) == 0 or float(torch.cdist(x[i:i + 1], cur).min()) > r:
                keep.append(i)
                cur = torch.cat([cur, x[i:i + 1]], 0)
        return x[keep] if keep else x[:0]

    def add_positives(self, x):
        new = self._thin(x, self.D_pos)
        if len(new):
            self.D_pos = torch.cat([self.D_pos, new], 0)

    def add_negatives(self, x):
        new = self._thin(x, self.D_neg)
        if len(new):
            self.D_neg = torch.cat([self.D_neg, new], 0)

    def sample_buffer(self, buf, n):
        if len(buf) == 0 or n <= 0:
            return None
        return buf[torch.randint(0, len(buf), (n,), device=self.dev)]

    def neg_count(self, gamma):
        if gamma <= 0:
            return 0
        c = int(round(self.a.batch_size * gamma / (1.0 - gamma)))
        return min(c, self.a.n_neg_max)

    def train_steps(self, steps, gamma_max):
        a = self.a
        loss_val, info = 0.0, {}
        for _ in range(steps):
            pos = self.sample_buffer(self.D_pos, a.n_pos)
            if pos is None:
                return loss_val, info
            gamma = float(torch.rand(1).item()) * gamma_max
            alpha = 1.0 / (1.0 - gamma)
            gen = self.gen(self.gen.sample_noise(a.batch_size, device=self.dev), alpha=alpha)
            neg = self.sample_buffer(self.D_neg, self.neg_count(gamma))

            if a.consolidation == "priming":
                with torch.no_grad():
                    push = self.gen(self.gen.sample_noise(a.batch_size, device=self.dev),
                                    alpha=alpha)
                loss, info = priming_loss(gen, pos, push, neg,
                                          eps=a.ot_eps, iters=a.ot_iters)
            else:
                loss, info = drift_loss(
                    gen.unsqueeze(0),
                    pos.unsqueeze(0),
                    neg.unsqueeze(0) if neg is not None else None,
                    R_list=self.R_list,
                    step=a.drift_step,
                    pull_marginal=not a.no_marginal,
                )
                loss = loss.mean()

            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.gen.parameters(), 2.0)
            self.opt.step()
            loss_val = float(loss)
        return loss_val, info

    def buffer_coverage(self):
        if self.dom.dim != 2 or len(self.D_pos) == 0:
            return 0.0
        p = self.D_pos.detach().cpu().numpy()
        H, _, _ = np.histogram2d(
            p[:, 0], p[:, 1], bins=self.bins,
            range=[[self.lo, self.hi], [self.lo, self.hi]],
        )
        return float(((H > 0) & self.V).sum() / max(self.V.sum(), 1))

    def evaluate(self, alpha=None, thresh=THRESH):
        alpha = self.a.alpha_eval if alpha is None else alpha
        with self.ema_weights():
            pts = self.gen.sample(self.a.eval_samples, alpha=alpha, device=self.dev).cpu().numpy()
        return self.dom.metrics(pts, thresh=thresh)

    @torch.no_grad()
    def level_radius(self, thresh):
        """Smallest r with Omega^tau contained in B(D_pos, r). The r of Prop 3.5."""
        if self.dom.dim != 2:
            return float("nan")
        ref = self.D_pos if len(self.D_pos) else self.D_data
        if len(ref) == 0:
            return float("nan")
        with self.ema_weights():
            pts = self.gen.sample(self.a.eval_samples, alpha=self.a.alpha_eval,
                                  device=self.dev).cpu().numpy()
        H, _, _ = np.histogram2d(
            pts[:, 0], pts[:, 1], bins=self.bins, density=True,
            range=[[self.lo, self.hi], [self.lo, self.hi]],
        )
        sup = H >= thresh
        if not sup.any():
            return 0.0
        c = torch.tensor(np.stack([self.X[sup], self.Y[sup]], -1),
                         dtype=torch.float32, device=self.dev)
        return float(torch.cdist(c, ref).min(dim=1).values.max()) + CELL * math.sqrt(0.5)
    
    @torch.no_grad()
    def time_sampling(self, n=50_000):
        with self.ema_weights():
            self.gen.sample(1024, alpha=self.a.alpha_eval, device=self.dev)
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            self.gen.sample(n, alpha=self.a.alpha_eval, device=self.dev)
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            return time.perf_counter() - t0

    @torch.no_grad()
    def probe(self, n, use_unc, record=None):
        a = self.a
        x0 = self.gen(self.gen.sample_noise(n, device=self.dev), alpha=1.0)
        anchor = self.gen(self.gen.sample_noise(a.anchor_n, device=self.dev), alpha=1.0)
        x = frontier_probe(
            x0, anchor, self.unc if use_unc else None, a.probe_steps, self.probe_step,
            a.probe_noise, beta=a.probe_beta, h_max=self.h_max, h_min=self.h_min,
            seed_h=self.seed_h, project=self.dom.project, record=record,
            mode=a.probe_mode, archive=self.archive, knn=a.knn, select=a.probe_select,
        )
        return x0, x
    
    def capture_probability(self, n, use_unc):
        """Monte Carlo estimate of nu_t(C): the chance one probe of this round lands in C."""
        cpu = torch.get_rng_state()
        gpu = torch.cuda.get_rng_state_all() if self.dev.type == "cuda" else None
        try:
            hits, left = 0, n
            while left > 0:
                b = min(left, 16384)
                _, x = self.probe(b, use_unc)
                hits += int(self.dom.in_component(x).sum())
                left -= b
            return hits / n
        finally:
            torch.set_rng_state(cpu)
            if gpu is not None:
                torch.cuda.set_rng_state_all(gpu)

    def visualize(self, x, y, i):
        if self.dom.dim != 2:
            return
        grid = torch.tensor(
            np.stack([self.X.ravel(), self.Y.ravel()], -1),
            dtype=torch.float32, device=self.dev,
        )
        li = self.unc.level_index(self.h_min)
        with torch.no_grad():
            Z = self.unc.variance(grid, li).reshape(self.bins, self.bins).cpu().numpy()

        with self.ema_weights():
            pts = self.gen.sample(self.a.eval_samples, alpha=self.a.alpha_eval,
                                  device=self.dev).cpu().numpy()
        H, _, _ = np.histogram2d(
            pts[:, 0], pts[:, 1], bins=self.bins, density=True,
            range=[[self.lo, self.hi], [self.lo, self.hi]],
        )

        fig, ax = plt.subplots(1, 2, figsize=(6, 3), constrained_layout=True)
        im = ax[0].imshow(Z.T, extent=(self.lo, self.hi, self.lo, self.hi),
                          origin="lower", cmap="YlGn", aspect="equal")
        fig.colorbar(im, ax=ax[0], shrink=0.8)
        ax[0].set_title("Posterior variance")
        xn, yn = x.cpu().numpy(), y.cpu().numpy().astype(bool)
        ax[0].scatter(xn[yn, 0], xn[yn, 1], s=2)
        ax[0].scatter(xn[~yn, 0], xn[~yn, 1], s=2)
        ax[0].set_xlim(self.lo, self.hi)
        ax[0].set_ylim(self.lo, self.hi)

        ax[1].imshow((H >= THRESH).T, extent=(self.lo, self.hi, self.lo, self.hi),
                     origin="lower", cmap="binary")
        ax[1].set_title(r"Model Support (p >= 0.01)")
        for k in range(2):
            ax[k].contour(self.X, self.Y, self.V, levels=[0.5], colors="black", alpha=0.3)

        d = self.a.dir / "frames"
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{i:04d}.png", dpi=150)
        plt.close(fig)

    def save(self, path):
        torch.save({
            "model": self.gen.state_dict(),
            "ema": self.ema.shadow,
            "args": vars(self.a),
            "D_pos": self.D_pos.detach().cpu(),
            "D_neg": self.D_neg.detach().cpu(),
            "unc": self.unc.state(),
            "n_queries": self.n_queries,
            "n_accepted": self.n_accepted,
        }, path)

    def fit_data(self, steps, batch=256, lr=1e-3):
        """Phase 1 by direct regression onto the pre-training data.

        The drift field cannot be used here: its target is old_gen + step * force
        with a fixed step size, so the fitted blob cannot contract below a floor
        set by drift_step. Phase 1 needs distribution matching, not expansion.
        """
        opt = torch.optim.Adam(self.gen.parameters(), lr=lr)
        n = len(self.D_data)
        loss_val = 0.0
        for _ in range(steps):
            eps = self.gen.sample_noise(batch, device=self.dev)
            gen = self.gen(eps, alpha=1.0)
            idx = torch.randint(0, n, (batch,), device=self.dev)
            tgt = self.D_data[idx]
            d = torch.cdist(gen, tgt)
            loss = 0.5 * (d.min(dim=1).values.pow(2).mean()
                          + d.min(dim=0).values.pow(2).mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.gen.parameters(), 2.0)
            opt.step()
            loss_val = float(loss)
        return loss_val

    def fit_recon(self, steps, batch=256, lr=1e-3):
        """Priming stage 1. Denoise pre-training data at the fixed corruption level s."""
        s = self.a.recon_level
        opt = torch.optim.Adam(self.gen.parameters(), lr=lr)
        n = len(self.D_data)
        loss_val = 0.0
        for _ in range(steps):
            x0 = self.D_data[torch.randint(0, n, (batch,), device=self.dev)]
            xs = (1.0 - s) * x0 + s * torch.randn_like(x0)
            loss = (self.gen(xs, alpha=1.0) - x0).pow(2).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.gen.parameters(), 2.0)
            opt.step()
            loss_val = float(loss)
        return loss_val

    def fit_data_ot(self, steps, batch=256, lr=1e-3):
        """Priming stage 2 on the pre-training data, the consolidation surrogate without rejections."""
        a = self.a
        opt = torch.optim.Adam(self.gen.parameters(), lr=lr)
        n = len(self.D_data)
        loss_val = 0.0
        for _ in range(steps):
            gen = self.gen(self.gen.sample_noise(batch, device=self.dev), alpha=1.0)
            with torch.no_grad():
                push = self.gen(self.gen.sample_noise(batch, device=self.dev), alpha=1.0)
            tgt = self.D_data[torch.randint(0, n, (batch,), device=self.dev)]
            loss, _ = priming_loss(gen, tgt, push, None, eps=a.ot_eps, iters=a.ot_iters)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.gen.parameters(), 2.0)
            opt.step()
            loss_val = float(loss)
        return loss_val
      
    def pretrain(self, logger):
        a = self.a
        if len(self.D_data) == 0:
            raise RuntimeError("phase 1 needs pre-training data: pass --n_data > 0")

        if a.consolidation == "priming":
            l = self.fit_recon(a.recon_steps)
            self.ema.reset(self.gen)
            m = self.evaluate(alpha=1.0, thresh=a.pretrain_tau)
            logger.info(f"(recon={a.recon_steps:05d}) loss {l:.5f} "
                        f"cov@{a.pretrain_tau} {m['cov']:.4f} sval {m['sample_val']:.4f}")
            above, fit = m["cov"] > a.pretrain_target_cov, self.fit_data_ot
        else:
            above, fit = True, self.fit_data

        m = None
        for k in range(a.pretrain_max_steps // a.pretrain_check_every):
            l = fit(a.pretrain_check_every)
            self.ema.reset(self.gen)
            m = self.evaluate(alpha=1.0, thresh=a.pretrain_tau)
            done = (m["cov"] <= a.pretrain_target_cov if above
                    else m["cov"] >= a.pretrain_target_cov)
            if k % 5 == 0 or done:
                logger.info(
                    f"(pretrain={(k + 1) * a.pretrain_check_every:05d}) loss {l:.5f} "
                    f"cov@{a.pretrain_tau} {m['cov']:.4f} val {m['val']:.4f} "
                    f"sval {m['sample_val']:.4f}"
                )
            if done:
                break
        return m if m is not None else self.evaluate(alpha=1.0, thresh=a.pretrain_tau)

    def run(self, logger):
        a = self.a

        travel = a.probe_steps * a.probe_step
        budget = a.num_iters * (a.samples_per_iter + a.model_samples) + self.n_queries
        logger.info(f"query budget: {budget} verifier calls over {a.num_iters} iterations")
        if self.dom.dim == 2:
            logger.info(f"grid: [{self.lo:.2f}, {self.hi:.2f}] x {self.bins} bins, cell {CELL}, "
                        f"|Omega*| {int(self.V.sum())} cells, island {int(self.island.sum())} cells")
        logger.info(f"domain: {a.domain}, dim {self.dom.dim}, scale {self.dom.scale:.4f}, "
                    f"h {self.h_max:.4f} -> {self.h_min:.4f}, step {self.probe_step:.4f}")
        logger.info(f"probe: travel {travel * self.dom.scale:.3f} units, "
                    f"beta {a.probe_beta}, gap {a.gap}")
        logger.info(f"frontier: gamma ~ U[0, {a.gamma_max}], alpha in "
                    f"[1, {1.0 / (1.0 - a.gamma_max):.3f}], eval at alpha {a.alpha_eval}")

        if a.resume_pretrained is not None:
            blob = torch.load(a.resume_pretrained, map_location=self.dev, weights_only=False)
            missing, unexpected = self.gen.load_state_dict(blob["model"], strict=False)
            if unexpected:
                raise RuntimeError(f"unexpected keys in {a.resume_pretrained}: {unexpected}")
            if missing:
                logger.info(f"initialized {len(missing)} refinement parameters from scratch; "
                            f"refine_out is zero-initialized so the map is unchanged at iter 0")
            shadow = {k: v.to(self.dev) for k, v in blob["ema"].items()}
            for k, v in self.gen.state_dict().items():
                if k not in shadow:
                    shadow[k] = v.detach().clone()
            self.ema.shadow = shadow
            m0 = self.evaluate(alpha=1.0, thresh=a.pretrain_tau)
            logger.info(f"resumed phase 1 from {a.resume_pretrained}")
        else:
            logger.info("phase 1: fitting generator to pre-training data")
            m0 = self.pretrain(logger)
        logger.info(f"phase 1 done: cov@{a.pretrain_tau} {m0['cov']:.4f} val {m0['val']:.4f} "
                    f"sval {m0['sample_val']:.4f}")
        self.save(a.dir / "checkpoints" / "pretrained.pt")

        use_unc = not a.no_uncertainty

        for i in range(a.num_iters):
            with self.timer("eval"):
                metrics = self.evaluate() if i % a.eval_every == 0 else {}
                if i % a.eval_every == 0:
                    r_tau = self.level_radius(a.radius_tau)
                    if math.isfinite(r_tau):
                        self.r_tau_max = max(self.r_tau_max, r_tau)
                    metrics["r_tau"] = r_tau

            if i % a.eval_every == 0:
                self._t["sample50k"] = self.time_sampling(50_000)

            nu_C = float("nan")
            if (a.capture_samples > 0 and a.samples_per_iter > 0
                    and hasattr(self.dom, "in_component")):
                nu_C = self.capture_probability(a.capture_samples, use_unc)
                self.mass_C += a.samples_per_iter * nu_C

            with self.timer("query"):
                rec, r_seed = {}, float("nan")
                if a.samples_per_iter > 0:
                    x0, x_probe = self.probe(a.samples_per_iter, use_unc, rec)
                    ref = self.D_pos if len(self.D_pos) else self.D_data
                    if len(ref):
                        r_seed = float(torch.cdist(x0, ref).min(dim=1).values.max())
                        self.r_seed_max = max(self.r_seed_max, r_seed)
                else:
                    x_probe = torch.zeros(0, self.dom.dim, device=self.dev)
                if a.model_samples > 0:
                    x_model = self.dom.project(self.gen(
                        self.gen.sample_noise(a.model_samples, device=self.dev), alpha=1.0
                    ).detach())
                else:
                    x_model = torch.zeros(0, self.dom.dim, device=self.dev)
                x = torch.cat([x_probe, x_model], 0)

            with self.timer("verify"):
                y = self.dom.verify(x)
                q0 = self.n_queries
                self.add_positives(x[y])
                self.add_negatives(x[~y])
                self.archive = torch.cat([self.archive, x.detach()], 0)
                self.n_queries += len(x)
                self.n_accepted += int(y.sum())

            with self.timer("unc"):
                if use_unc and len(x):
                    self.unc.update(x, y.float())

            with self.timer("train"):
                # ActFlow gates fine-tuning on total valid samples collected.
                loss, dinfo = 0.0, {}
                if len(self.D_pos) >= a.ft_min_dataset_size:
                    loss, dinfo = self.train_steps(a.drift_steps, a.gamma_max)
                    self.ema.update(self.gen)

            with self.timer("visualize"):
                if i % a.eval_every == 0:
                    self.visualize(x, y, i)

            ck = a.dir / "checkpoints"
            ck.mkdir(parents=True, exist_ok=True)
            self.save(ck / "last.pt")
            if a.ckpt_every > 0 and i % a.ckpt_every == 0:
                self.save(ck / f"ckpt_{i}.pt")

            metrics["loss"] = loss

            for k, v in dinfo.items():
                if k.startswith("share_"):
                    metrics[k] = float(v)
            metrics["probe_valid"] = float(y[:len(x_probe)].float().mean()) if len(x_probe) else 0.0
            metrics["model_valid"] = float(y[len(x_probe):].float().mean()) if len(x_model) else 0.0
            metrics["n_pos"] = len(self.D_pos)
            metrics["n_neg"] = len(self.D_neg)
            metrics["n_queries"] = self.n_queries
            metrics["n_accepted"] = self.n_accepted
            if hasattr(self.dom, "in_component") and len(x):
                hit = self.dom.in_component(x)
                self.n_hits += int(hit.sum())
                if self.first_hit < 0 and bool(hit.any()):
                    self.first_hit = q0 + int(hit.nonzero()[0, 0])
                metrics["hits_C"] = self.n_hits
                metrics["first_hit"] = self.first_hit
                if math.isfinite(nu_C):
                    metrics["nu_C"] = nu_C
                    metrics["mass_C"] = self.mass_C
            metrics["buf_cov"] = self.buffer_coverage()
            if len(x_probe):
                metrics["r_seed"] = r_seed
                for k in ("acq_ratio", "travel"):
                    if k in rec:
                        metrics[k] = rec[k]
            metrics["r_max"] = max(self.r_seed_max, self.r_tau_max)
            if use_unc and len(x):
                with torch.no_grad():
                    li = self.unc.level_index(self.h_min)
                    metrics["var"] = float(self.unc.variance(x, li).mean())
            logger.info(f"(iter={i:05d}) " + ", ".join(f"{k}: {v:.4f}" for k, v in metrics.items()))
            self.flush(i)
            if a.stop_first_hit and self.first_hit >= 0:
                logger.info(f"stopping at first hit, iteration {i}")
                break

def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--gap", type=float, default=0.0)
    p.add_argument("--box", type=float, default=0.0)
    p.add_argument("--domain", type=str, default="toy", choices=["toy", "protein"])
    p.add_argument("--plddt_thresh", type=float, default=65.0)
    p.add_argument("--fold_batch", type=int, default=32)
    p.add_argument("--n_ref", type=int, default=1000)
    p.add_argument("--cluster_tau", type=float, default=0.35)

    # loop. samples_per_iter + model_samples is the per-iteration verifier budget;
    # ActFlow's toy uses 64 guided samples over 500 iterations, so the faithful
    # matched cell is 64 probes and 0 unguided model samples.
    p.add_argument("--num_iters", type=int, default=500)
    p.add_argument("--drift_steps", type=int, default=100)
    p.add_argument("--samples_per_iter", type=int, default=64)
    p.add_argument("--model_samples", type=int, default=0)

    # phase 1, matched to the ActFlow pre-trained model's generable set
    p.add_argument("--pretrain_target_cov", type=float, default=0.0116)
    p.add_argument("--pretrain_tau", type=float, default=0.01)
    p.add_argument("--pretrain_check_every", type=int, default=50)
    p.add_argument("--pretrain_max_steps", type=int, default=8000)
    p.add_argument("--resume_pretrained", type=Path, default=None)

    # generator
    p.add_argument("--noise_dim", type=int, default=16)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--gen_steps", type=int, default=1)
    p.add_argument("--ema_decay", type=float, default=0.99)

    # drift loss and frontier. gamma is a count ratio, not a coefficient:
    # C_n = round(batch_size * gamma / (1 - gamma)) makes the negative side of the
    # field an exact draw from (1 - gamma) q_theta + gamma p_neg.
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--n_pos", type=int, default=512)
    p.add_argument("--n_neg_max", type=int, default=1024)
    p.add_argument("--n_data", type=int, default=512)
    p.add_argument("--drift_step", type=float, default=0.05)
    p.add_argument("--R_list", type=str, default="0.02,0.05,0.2")

    p.add_argument("--gamma_max", type=float, default=0.5)
    p.add_argument("--alpha_eval", type=float, default=1.0)
    p.add_argument("--thin_radius", type=float, default=0.05)
    p.add_argument("--consolidation", type=str, default="drift",
                   choices=["drift", "priming"])
    p.add_argument("--recon_steps", type=int, default=2000)
    p.add_argument("--recon_level", type=float, default=0.8)
    p.add_argument("--ot_eps", type=float, default=0.05)
    p.add_argument("--ot_iters", type=int, default=50)

    # verifier posterior. Defaults match adm/uncertainty/gp.py: RBF at lengthscale
    # 0.1, gpytorch GaussianLikelihood default noise log 2, never trained.
    p.add_argument("--rff_features", type=int, default=1024)
    p.add_argument("--lengthscale", type=float, default=-1.0)
    p.add_argument("--gp_noise", type=float, default=math.log(2.0))
    p.add_argument("--levels", type=str, default="1.0,0.6,0.36,0.21,0.13,0.1")
    p.add_argument("--seed_posterior", action="store_true")

    # probe. Every probe takes probe_steps steps of size probe_step, so travel is
    # probe_steps * probe_step.
    p.add_argument("--probe_steps", type=int, default=40)
    p.add_argument("--probe_step", type=float, default=0.05)
    p.add_argument("--probe_noise", type=float, default=0.0)
    p.add_argument("--probe_beta", type=float, default=0.0)
    p.add_argument("--probe_h_max", type=float, default=1.0)
    p.add_argument("--probe_h_min", type=float, default=0.1)
    p.add_argument("--probe_seed_h", type=float, default=-1.0)
    p.add_argument("--probe_select", action="store_true")
    p.add_argument("--radius_tau", type=float, default=0.05)
    p.add_argument("--anchor_n", type=int, default=512)
    p.add_argument("--seed_buffer", action="store_true")
    p.add_argument("--ft_min_dataset_size", type=int, default=0)

    p.add_argument("--probe_mode", type=str, default="occupancy",
                   choices=["occupancy", "random_direction", "knn_novelty"])
    p.add_argument("--knn", type=int, default=15)
    p.add_argument("--capture_samples", type=int, default=0)
    p.add_argument("--stop_first_hit", action="store_true")

    # eval
    p.add_argument("--eval_samples", type=int, default=50000)
    p.add_argument("--eval_every", type=int, default=10)
    p.add_argument("--ckpt_every", type=int, default=100)

    # ablations
    p.add_argument("--no_uncertainty", action="store_true")
    p.add_argument("--no_marginal", action="store_true")

    return p


def main():
    a = build_parser().parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)
    (a.dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(a.dir / "args.yaml", "w") as f:
        yaml.safe_dump({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, f)

    logger = setup_logger(a.dir, a.verbose)
    logger.info(f"device={dev}")
    DriftLoop(a, dev).run(logger)


if __name__ == "__main__":
    main()