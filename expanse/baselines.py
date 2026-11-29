import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from expanse.core import DATA_MEAN, build_domain
from expanse.run import setup_logger

LOG_2PI = math.log(2.0 * math.pi)
LOG_STD_MIN = math.log(0.02)
LOG_STD_MAX = math.log(32.0)


class MixtureDensity(nn.Module):
    def __init__(self, components=64, dim=2):
        super().__init__()
        self.k, self.dim = int(components), int(dim)
        self.logits = nn.Parameter(torch.zeros(self.k))
        self.mean = nn.Parameter(torch.zeros(self.k, self.dim))
        self.log_std = nn.Parameter(torch.zeros(self.k, self.dim))

    def scales(self):
        return self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)

    def log_prob(self, x):
        ls = self.scales()
        z = (x.unsqueeze(1) - self.mean.unsqueeze(0)) * torch.exp(-ls).unsqueeze(0)
        comp = -0.5 * z.pow(2).sum(-1) - ls.sum(-1).unsqueeze(0) - 0.5 * self.dim * LOG_2PI
        return torch.logsumexp(comp + F.log_softmax(self.logits, 0).unsqueeze(0), dim=1)

    def component_samples(self, m):
        eps = torch.randn(self.k, m, self.dim, device=self.mean.device)
        return self.mean.unsqueeze(1) + self.scales().exp().unsqueeze(1) * eps

    @torch.no_grad()
    def sample(self, n):
        idx = torch.multinomial(F.softmax(self.logits, 0), n, replacement=True)
        eps = torch.randn(n, self.dim, device=self.mean.device)
        return self.mean[idx] + self.scales().exp()[idx] * eps

class DesignPrior:
    def __init__(self, kind, std, lo, hi, wall, device):
        self.kind, self.std = kind, float(std)
        self.lo, self.hi, self.wall = float(lo), float(hi), float(wall)
        self.center = DATA_MEAN.to(device)
        self.dev = device

    def log_prob(self, x):
        if self.kind == "gaussian":
            d2 = (x - self.center).pow(2).sum(-1)
            return -0.5 * d2 / self.std ** 2 - 2.0 * math.log(self.std) - LOG_2PI
        out = (x - x.clamp(self.lo, self.hi)).pow(2).sum(-1)
        return -2.0 * math.log(self.hi - self.lo) - self.wall * out

    def weight(self, x):
        if self.kind == "gaussian":
            return self.log_prob(x).exp()
        return torch.ones(len(x), device=x.device)

    def sample(self, n):
        if self.kind == "gaussian":
            return self.center + self.std * torch.randn(n, 2, device=self.dev)
        return self.lo + (self.hi - self.lo) * torch.rand(n, 2, device=self.dev)

    def init_scale(self):
        return self.std if self.kind == "gaussian" else (self.hi - self.lo) / 8.0


class DensityLoop:
    def __init__(self, args, device):
        self.a, self.dev = args, device
        self.dom = build_domain(args, device)
        self.prior = DesignPrior(args.prior, args.prior_std, -self.dom.box, self.dom.box,
                                 args.wall, device)
        self.q = MixtureDensity(args.components, self.dom.dim).to(device)
        self.cpe = nn.Sequential(
            nn.Linear(self.dom.dim, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1),
        ).to(device)
        self.opt_q = torch.optim.Adam(self.q.parameters(), lr=args.lr)
        self.opt_cpe = torch.optim.Adam(self.cpe.parameters(), lr=args.lr)
        self.cpe_ready = False

        data = self.dom.pretrain_data(args.n_data, device, args.seed)
        self.X = data
        self.Y = torch.ones(len(data), dtype=torch.bool, device=device)
        self.n_queries, self.n_accepted = 0, 0
        self.n_hits, self.first_hit = 0, -1
        self.theta0 = None

    def fit_prior(self, steps):
        with torch.no_grad():
            self.q.mean.copy_(self.prior.sample(self.q.k))
            self.q.log_std.fill_(min(math.log(self.prior.init_scale()), LOG_STD_MAX - 1e-3))
            self.q.logits.zero_()
        for _ in range(steps):
            loss = -self.q.log_prob(self.prior.sample(self.a.batch_size)).mean()
            self.opt_q.zero_grad(set_to_none=True)
            loss.backward()
            self.opt_q.step()
        self.theta0 = [p.detach().clone() for p in self.q.parameters()]

    def reset_proposal(self):
        with torch.no_grad():
            for p, p0 in zip(self.q.parameters(), self.theta0):
                p.copy_(p0)
        self.opt_q = torch.optim.Adam(self.q.parameters(), lr=self.a.lr)

    def fit_cpe(self, steps):
        self.cpe_ready = bool(self.Y.any()) and bool((~self.Y).any())
        if not self.cpe_ready:
            return 0.0
        loss_val = 0.0
        for _ in range(steps):
            idx = torch.randint(0, len(self.X), (self.a.batch_size,), device=self.dev)
            logit = self.cpe(self.X[idx]).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logit, self.Y[idx].float())
            self.opt_cpe.zero_grad(set_to_none=True)
            loss.backward()
            self.opt_cpe.step()
            loss_val = float(loss)
        return loss_val

    def elbo(self):
        x = self.q.component_samples(self.a.mc_samples).reshape(-1, self.dom.dim)
        val = self.prior.log_prob(x) - self.q.log_prob(x)
        if self.cpe_ready:
            val = val + F.logsigmoid(self.cpe(x).squeeze(-1))
        w = F.softmax(self.q.logits, 0)
        return (w * val.reshape(self.q.k, -1).mean(1)).sum()

    def utility_loss(self):
        idx = torch.randint(0, len(self.X), (self.a.batch_size,), device=self.dev)
        x, u = self.X[idx], self.Y[idx].float()
        logq = self.q.log_prob(x)
        loss = -(self.prior.weight(x) * u * logq)
        if self.a.genbo_loss == "bfkl":
            loss = loss + logq.exp()
        loss = loss.mean()
        if self.a.reg > 0:
            n = len(self.X)
            lam = self.a.reg * math.log(n) ** 2 / n
            p = torch.cat([t.reshape(-1) for t in self.q.parameters()])
            p0 = torch.cat([t.reshape(-1) for t in self.theta0])
            loss = loss + lam * (p - p0).pow(2).mean()
        return loss

    def fit_proposal(self, steps):
        loss_val = 0.0
        for _ in range(steps):
            loss = -self.elbo() if self.a.method == "vsd" else self.utility_loss()
            self.opt_q.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
            self.opt_q.step()
            loss_val = float(loss)
        return loss_val

    def evaluate(self):
        return self.dom.metrics(self.q.sample(self.a.eval_samples).cpu().numpy(), thresh=self.a.tau)

    def save(self, path):
        torch.save({"model": self.q.state_dict(), "cpe": self.cpe.state_dict(),
                    "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(self.a).items()},
                    "n_queries": self.n_queries, "n_accepted": self.n_accepted}, path)

    def run(self, logger):
        a = self.a
        ck = a.dir / "checkpoints"
        ck.mkdir(parents=True, exist_ok=True)
        self.fit_prior(a.init_steps)
        m0 = self.evaluate()
        logger.info(f"initial proposal: cov@{a.tau} {m0['cov']:.4f} island {m0['island']:.4f} "
                    f"sval {m0['sample_val']:.4f}")
        self.save(ck / "pretrained.pt")

        for i in range(a.num_iters):
            metrics = {}
            if i % a.eval_every == 0:
                m = self.evaluate()
                metrics.update({"cov": m["cov"], "island": m["island"], "sample_val": m["sample_val"]})

            if a.method == "vsd":
                metrics["cpe_loss"] = self.fit_cpe(a.cpe_steps)
            steps = a.fit_steps
            if a.refit:
                self.reset_proposal()
                steps = a.refit_steps
            metrics["loss"] = self.fit_proposal(steps)

            x = self.dom.project(self.q.sample(a.samples_per_iter)).detach()
            y = self.dom.verify(x)
            hit = self.dom.in_component(x)
            if self.first_hit < 0 and bool(hit.any()):
                self.first_hit = self.n_queries + int(hit.nonzero()[0, 0])
            self.n_hits += int(hit.sum())
            self.X = torch.cat([self.X, x], 0)
            self.Y = torch.cat([self.Y, y], 0)
            self.n_queries += len(x)
            self.n_accepted += int(y.sum())

            metrics["query_valid"] = float(y.float().mean())
            metrics["n_queries"] = self.n_queries
            metrics["n_accepted"] = self.n_accepted
            metrics["hits_C"] = self.n_hits
            metrics["first_hit"] = self.first_hit
            logger.info(f"(iter={i:05d}) " + ", ".join(f"{k}: {v:.4f}" for k, v in metrics.items()))

            self.save(ck / "last.pt")
            if a.ckpt_every > 0 and i % a.ckpt_every == 0:
                self.save(ck / f"ckpt_{i}.pt")


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--gap", type=float, default=0.0)
    p.add_argument("--box", type=float, default=0.0)
    p.add_argument("--domain", type=str, default="toy")
    p.add_argument("--method", type=str, required=True, choices=["vsd", "genbo"])
    p.add_argument("--prior", type=str, default="gaussian", choices=["gaussian", "uniform"])
    p.add_argument("--prior_std", type=float, default=0.1)
    p.add_argument("--wall", type=float, default=50.0)
    p.add_argument("--num_iters", type=int, default=500)
    p.add_argument("--samples_per_iter", type=int, default=64)
    p.add_argument("--n_data", type=int, default=512)
    p.add_argument("--components", type=int, default=64)
    p.add_argument("--init_steps", type=int, default=2000)
    p.add_argument("--fit_steps", type=int, default=200)
    p.add_argument("--cpe_steps", type=int, default=100)
    p.add_argument("--mc_samples", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--genbo_loss", type=str, default="bfkl", choices=["bfkl", "fkl"])
    p.add_argument("--reg", type=float, default=0.0)
    p.add_argument("--refit", action="store_true")
    p.add_argument("--refit_steps", type=int, default=5000)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--eval_samples", type=int, default=50000)
    p.add_argument("--eval_every", type=int, default=10)
    p.add_argument("--ckpt_every", type=int, default=100)
    return p


def main():
    a = build_parser().parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(a.dir / "args.yaml", "w") as f:
        yaml.safe_dump({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, f)
    logger = setup_logger(a.dir, a.verbose)
    logger.info(f"device={dev}")
    DensityLoop(a, dev).run(logger)


if __name__ == "__main__":
    main()