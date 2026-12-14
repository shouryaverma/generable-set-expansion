import math
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class DriftGenerator(nn.Module):
    def __init__(
        self,
        noise_dim: int = 16,
        out_dim: int = 2,
        hidden: int = 256,
        depth: int = 4,
        steps: int = 1,
    ):
        super().__init__()
        self.noise_dim = noise_dim
        self.out_dim = out_dim
        self.steps = int(steps)

        self.inp = nn.Linear(noise_dim, hidden)
        self.blocks = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
             for _ in range(depth)]
        )
        if out_dim > 4 * hidden:
            self.out = nn.Sequential(
                nn.Linear(hidden, 4 * hidden), nn.SiLU(), nn.Linear(4 * hidden, out_dim)
            )
            nn.init.zeros_(self.out[-1].bias)
        else:
            self.out = nn.Linear(hidden, out_dim)
            nn.init.zeros_(self.out.bias)

        self.alpha_emb = nn.Sequential(
            nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, 2 * hidden)
        )
        nn.init.zeros_(self.alpha_emb[-1].weight)
        nn.init.zeros_(self.alpha_emb[-1].bias)

        if self.steps > 1:
            self.x_inp = nn.Linear(out_dim, hidden)
            self.step_emb = nn.Embedding(self.steps, hidden)
            self.refine_blocks = nn.ModuleList(
                [nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
                 for _ in range(depth)]
            )
            self.refine_out = nn.Linear(hidden, out_dim)
            nn.init.zeros_(self.refine_out.weight)
            nn.init.zeros_(self.refine_out.bias)

    def _film(self, n: int, alpha, device):
        if not torch.is_tensor(alpha):
            alpha = torch.full((n, 1), float(alpha), device=device)
        alpha = alpha.reshape(-1, 1).to(device).float()
        if alpha.shape[0] == 1:
            alpha = alpha.expand(n, 1)
        la = alpha.clamp_min(1.0).log()
        sc, sh = self.alpha_emb(la).chunk(2, dim=-1)
        return la * sc, la * sh

    def trunk(self, eps: torch.Tensor, alpha=1.0) -> torch.Tensor:
        sc, sh = self._film(eps.shape[0], alpha, eps.device)
        h = self.inp(eps) * (1.0 + sc) + sh
        for blk in self.blocks:
            h = h + blk(h)
        return self.out(h)

    def refine_step(self, x: torch.Tensor, eps: torch.Tensor, s: int) -> torch.Tensor:
        idx = torch.full((x.shape[0],), s, dtype=torch.long, device=x.device)
        h = self.x_inp(x) + self.inp(eps) + self.step_emb(idx)
        for blk in self.refine_blocks:
            h = h + blk(h)
        return self.refine_out(h)

    def forward(self, eps: torch.Tensor, alpha=1.0) -> torch.Tensor:
        x = self.trunk(eps, alpha)
        for s in range(1, self.steps):
            x = x + self.refine_step(x, eps, s)
        return x

    def sample_noise(self, n: int, device=None) -> torch.Tensor:
        return torch.randn(n, self.noise_dim, device=device)

    @torch.no_grad()
    def sample(self, n: int, alpha=1.0, batch_size: int = 16384, device=None) -> torch.Tensor:
        outs = []
        left = n
        while left > 0:
            b = min(batch_size, left)
            outs.append(self(self.sample_noise(b, device=device), alpha=alpha))
            left -= b
        return torch.cat(outs, dim=0)

    def sample_guided(self, n: int, grad_fn, weight: float, alpha=1.0, device=None) -> torch.Tensor:
        eps = self.sample_noise(n, device=device)
        with torch.no_grad():
            x = self.trunk(eps, alpha)
        if weight <= 0:
            with torch.no_grad():
                for s in range(1, self.steps):
                    x = x + self.refine_step(x, eps, s)
            return x.detach()

        for s in range(1, max(self.steps, 2)):
            g = grad_fn(x)
            g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            x = x + weight * g
            if s < self.steps:
                with torch.no_grad():
                    x = x + self.refine_step(x, eps, s)
        return x.detach()


# ---------------------------------------------------------------------------
# Drifting loss
# ---------------------------------------------------------------------------

def drift_loss(
    gen: torch.Tensor,
    fixed_pos: torch.Tensor,
    fixed_neg: Optional[torch.Tensor] = None,
    R_list: Sequence[float] = (0.02, 0.05, 0.2),
    step: float = 0.05,
    tangent: bool = False,
    force_cap: Optional[float] = None,
    pull_marginal: bool = True,
    n_grad: Optional[int] = None,
):
    B, C_g, S = gen.shape
    dev, dt = gen.device, torch.float32

    gen = gen.to(dt)
    fixed_pos = fixed_pos.to(dt)
    if fixed_neg is None or fixed_neg.shape[1] == 0:
        fixed_neg = gen.new_zeros((B, 0, S))
    fixed_neg = fixed_neg.to(dt)
    C_p, C_n = fixed_pos.shape[1], fixed_neg.shape[1]

    old_gen = gen.detach()
    targets = torch.cat([old_gen, fixed_neg, fixed_pos], dim=1)

    info = {}
    with torch.no_grad():
        dist = torch.cdist(old_gen, targets)

        keep = torch.cat([
            torch.arange(0, C_g, device=dev),
            torch.arange(C_g + C_n, C_g + C_n + C_p, device=dev),
        ])
        scale = dist[:, :, keep].mean(dim=(1, 2)).clamp_min(1e-3).view(B, 1, 1)
        info["scale"] = scale.mean()
        info["gamma"] = torch.tensor(C_n / max(C_g + C_n, 1), device=dev)

        scale_inputs = (scale / (S ** 0.5)).clamp_min(1e-3)
        old_gen_s = old_gen / scale_inputs
        targets_s = targets / scale_inputs
        dist_n = dist / scale

        self_mask = torch.zeros(1, C_g, C_g + C_n + C_p, dtype=torch.bool, device=dev)
        self_mask[0, :, :C_g] = torch.eye(C_g, dtype=torch.bool, device=dev)

        force_total = torch.zeros_like(old_gen_s)

        for R in R_list:
            logits = (-dist_n / R).masked_fill(self_mask, float("-inf"))

            if pull_marginal and C_p > 0:
                log_aff = 0.5 * (F.log_softmax(logits, dim=-1) + F.log_softmax(logits, dim=-2))
                log_pos = log_aff[:, :, C_g + C_n:]
                log_share = torch.logsumexp(log_pos, dim=1, keepdim=True)
                log_mean = torch.logsumexp(log_share, dim=2, keepdim=True) - math.log(C_p)
                info[f"share_{R}"] = (log_share.amin(dim=2, keepdim=True) - log_mean).exp().mean()
                aff = torch.cat([log_aff[:, :, :C_g + C_n],
                                 log_pos - log_share + log_mean], dim=-1).exp()
            else:
                a_row = F.softmax(logits, dim=-1)
                a_col = F.softmax(logits, dim=-2)
                aff = (a_row * a_col).clamp_min(0.0).sqrt()

            split = C_g + C_n
            aff_neg, aff_pos = aff[:, :, :split], aff[:, :, split:]

            r_neg = -aff_neg * aff_pos.sum(dim=-1, keepdim=True)
            r_pos = aff_pos * aff_neg.sum(dim=-1, keepdim=True)
            coeff = torch.cat([r_neg, r_pos], dim=-1)

            force = torch.bmm(coeff, targets_s)

            f_rms = (force ** 2).mean(dim=(1, 2), keepdim=True).clamp_min(1e-12).sqrt()
            info[f"force_{R}"] = f_rms.mean()
            if force_cap is None:
                force_total = force_total + force / f_rms
            else:
                force_total = force_total + force / f_rms.clamp_min(force_cap)

        if tangent:
            u = old_gen / old_gen.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            force_total = force_total - (force_total * u).sum(-1, keepdim=True) * u

        info["force_rms"] = (force_total ** 2).mean().clamp_min(1e-12).sqrt()
        goal_s = old_gen_s + step * force_total

    diff = gen / scale_inputs - goal_s
    if n_grad is not None:
        diff = diff[:, :n_grad]
    loss = (diff ** 2).mean(dim=(1, 2))
    info = {k: v.detach() for k, v in info.items()}
    return loss, info


# ---------------------------------------------------------------------------
# Priming consolidation: entropic optimal transport surrogate
# ---------------------------------------------------------------------------

def sinkhorn_plan(C: torch.Tensor, eps: float, iters: int, rho: float = math.inf,
                  log_b: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Entropic plan between a uniform source marginal and the target marginal exp(log_b), which
    is uniform when log_b is None. A finite rho relaxes both marginals by KL at strength rho, so
    a pair at cost C carries mass of order exp(-C / (2 rho + eps)) and a point with no partner
    in reach carries none."""
    n, m = C.shape
    log_a = torch.full((n,), -math.log(n), device=C.device, dtype=C.dtype)
    if log_b is None:
        log_b = torch.full((m,), -math.log(m), device=C.device, dtype=C.dtype)
    k = 1.0 if math.isinf(rho) else rho / (rho + eps)
    f = torch.zeros(n, device=C.device, dtype=C.dtype)
    g = torch.zeros(m, device=C.device, dtype=C.dtype)
    for _ in range(iters):
        f = k * eps * (log_a - torch.logsumexp((g[None, :] - C) / eps, dim=1))
        g = k * eps * (log_b - torch.logsumexp((f[:, None] - C) / eps, dim=0))
    return torch.exp((f[:, None] + g[None, :] - C) / eps)


def ot_cost(x: torch.Tensor, y: torch.Tensor, eps: float, iters: int,
            rho: float = math.inf, log_b: Optional[torch.Tensor] = None) -> torch.Tensor:
    C = 0.5 * (x[:, None, :] - y[None, :, :]).pow(2).sum(-1)
    with torch.no_grad():
        P = sinkhorn_plan(C.detach(), eps, iters, rho, log_b)
    return (P * C).sum()


def priming_loss(
    gen: torch.Tensor,
    pos: torch.Tensor,
    push_gen: torch.Tensor,
    neg: Optional[torch.Tensor] = None,
    eps: float = 0.05,
    iters: int = 50,
):
    """OT(gen, pos) - OT(gen, mix). The repelling set mix is the push draw carrying mass
    1 - gamma and the rejections carrying mass gamma = n_neg / (n_push + n_neg), each spread
    uniformly over its points. The repelling term is a balanced transport cost like the pull, so
    its force vanishes when the generator matches the mixture of its own draw and the
    rejections, which a separate unbalanced rejection term does not."""
    n_push = len(push_gen)
    n_neg = 0 if neg is None else len(neg)
    gamma = n_neg / (n_push + n_neg)
    with torch.no_grad():
        scale = torch.cdist(gen, pos).mean().clamp_min(1e-3)
    x, y, q = gen / scale, pos / scale, push_gen / scale
    log_b = None
    if n_neg:
        q = torch.cat([q, neg / scale], 0)
        log_b = torch.cat([
            torch.full((n_push,), math.log((1.0 - gamma) / n_push),
                       device=gen.device, dtype=gen.dtype),
            torch.full((n_neg,), math.log(gamma / n_neg),
                       device=gen.device, dtype=gen.dtype),
        ])
    pull = ot_cost(x, y, eps, iters)
    repel = ot_cost(x, q, eps, iters, log_b=log_b)
    info = {"scale": scale, "gamma": torch.tensor(gamma, device=gen.device),
            "pull": pull.detach(), "repel": repel.detach()}
    return pull - repel, info


# ---------------------------------------------------------------------------
# Occupancy posterior
# ---------------------------------------------------------------------------

class VerifierPosterior(nn.Module):
    """Kernel posterior of the verifier labels over every past query, at a ladder of bandwidths.

    At level h the kernel is k(x, x') = exp(-|x - x'|^2 / (2 L_h^2)) with L_h^2 = ell^2 + 2 h^2.
    With S(x) = sum_i k(x, x_i), the variance is noise / (noise + S(x)) and the mean is
    sum_i k(x, x_i) y_i / (noise + S(x)). Far from every query the variance is 1 and the mean 0
    at every bandwidth and for any number of queries, so the occupancy signal has no capacity
    limit. An evaluation costs time linear in the number of queries."""

    GPYTORCH_DEFAULT_NOISE = math.log(2.0)

    def __init__(
        self,
        in_dim: int = 2,
        lengthscale: float = 0.1,
        noise: float = GPYTORCH_DEFAULT_NOISE,
        levels=(1.0, 0.6, 0.36, 0.21, 0.13, 0.1),
        device=None,
        chunk: int = 4096,
    ):
        super().__init__()
        self.noise = float(noise)
        self.ell = float(lengthscale)
        self.levels = tuple(sorted((float(h) for h in levels), reverse=True))
        self.chunk = int(chunk)
        L_h = torch.tensor([math.sqrt(self.ell ** 2 + 2.0 * h ** 2) for h in self.levels])
        self.register_buffer("L_h", L_h.to(device))
        self.register_buffer("X", torch.zeros(0, in_dim, device=device))
        self.register_buffer("y", torch.zeros(0, device=device))

    @property
    def n_obs(self) -> int:
        return len(self.X)

    def level_index(self, h: float) -> int:
        lh = math.log(max(float(h), 1e-6))
        return min(
            range(len(self.levels)),
            key=lambda i: abs(math.log(self.levels[i]) - lh),
        )

    @torch.no_grad()
    def update(self, x: torch.Tensor, y: torch.Tensor):
        self.X = torch.cat([self.X, x.detach().to(self.X)], 0)
        self.y = torch.cat([self.y, y.detach().to(self.y).reshape(-1)], 0)

    def terms(self, x: torch.Tensor, li: int):
        """log S(x) and the kernel-weighted mean of the labels at level li, in chunks of x."""
        if self.n_obs == 0:
            return (torch.full((len(x),), -math.inf, device=x.device),
                    torch.zeros(len(x), device=x.device))
        two_l2 = 2.0 * self.L_h[li] ** 2
        sq = self.X.pow(2).sum(-1)
        lse, ybar = [], []
        for a in range(0, len(x), self.chunk):
            xb = x[a:a + self.chunk]
            d2 = (xb.pow(2).sum(-1, keepdim=True) + sq - 2.0 * xb @ self.X.T).clamp_min(0.0)
            logk = -d2 / two_l2
            lse.append(torch.logsumexp(logk, dim=1))
            ybar.append(torch.softmax(logk, dim=1) @ self.y)
        return torch.cat(lse), torch.cat(ybar)

    def variance(self, x: torch.Tensor, li: int) -> torch.Tensor:
        lse, _ = self.terms(x, li)
        return torch.sigmoid(math.log(self.noise) - lse)

    def mean(self, x: torch.Tensor, li: int) -> torch.Tensor:
        lse, ybar = self.terms(x, li)
        return torch.sigmoid(lse - math.log(self.noise)) * ybar

    def variance_grad(self, x: torch.Tensor, li: int) -> torch.Tensor:
        with torch.enable_grad():
            xr = x.detach().requires_grad_(True)
            (g,) = torch.autograd.grad(self.variance(xr, li).sum(), xr)
        return g.detach()

    def state(self) -> dict:
        return {
            "X": self.X.detach().cpu(),
            "y": self.y.detach().cpu(),
            "L_h": self.L_h.detach().cpu(),
            "levels": self.levels,
            "noise": self.noise,
            "ell": self.ell,
        }

    @torch.no_grad()
    def load(self, st: dict):
        dev = self.L_h.device
        self.X = st["X"].to(dev)
        self.y = st["y"].to(dev)
        self.L_h.copy_(st["L_h"].to(dev))
        self.levels = tuple(st["levels"])
        self.noise = float(st["noise"])
        self.ell = float(st["ell"])


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------

def knn_direction(x: torch.Tensor, archive: torch.Tensor, k: int) -> torch.Tensor:
    dist = torch.cdist(x, archive)
    k = min(k, archive.shape[0])
    d_k, idx = torch.topk(dist, k, dim=1, largest=False)
    unit = (x.unsqueeze(1) - archive[idx]) / d_k.unsqueeze(-1).clamp_min(1e-8)
    return unit.mean(dim=1)

def query_score(unc, x: torch.Tensor, li: int) -> torch.Tensor:
    """Posterior variance times the upper confidence bound on validity at bandwidth level li.
    The bound is the posterior mean of the verifier labels plus one posterior standard deviation,
    clipped to [0, 1]. A design far from every query scores near 1, a design among known
    positives scores its variance, and a design among known rejections about its variance to the
    power 1.5."""
    with torch.no_grad():
        v = unc.variance(x, li).clamp_min(0.0)
        u = (unc.mean(x, li) + v.sqrt()).clamp(0.0, 1.0)
    return v * u

def frontier_probe(
    x0: torch.Tensor,
    anchor: torch.Tensor,
    unc,
    steps: int,
    step_size: float,
    noise: float = 0.0,
    beta: float = 0.0,
    h_max: float = 1.0,
    h_min: float = 0.1,
    seed_h: float = 1.0,
    project=None,
    record: dict = None,
    mode: str = "occupancy",
    archive: torch.Tensor = None,
    knn: int = 15,
    select: bool = False,
) -> torch.Tensor:
    """Perturb the generator samples x0 at scale seed_h, then take steps unit steps of size
    step_size in the direction mode picks. Without select the query is the end of the path. With
    select it is the point on the path, seed included, with the largest query_score at bandwidth
    h_min, so the path may cross designs known to be invalid while the query lands where a new
    valid design is most likely. The caller draws x0 and anchor from its own generator, so one
    probe serves every paradigm.

    record receives the seeds, the path length from each seed to its query, which bounds the
    distance between them, the mean, median and 90th percentile of that length, the fraction of
    queries at their seed, and the acquisition ratio when the prior term is on."""
    if mode not in ("occupancy", "random_direction", "knn_novelty"):
        raise ValueError(f"unknown probe mode: {mode}")
    if project is None:
        project = lambda z: z

    with torch.no_grad():
        seed = project(x0 + seed_h * torch.randn_like(x0))
    x = seed
    walk = torch.zeros(len(x), device=x.device)

    use_acq = unc is not None and unc.n_obs > 0
    run_steps = steps
    if mode == "occupancy" and not (use_acq or beta > 0):
        run_steps = 0
    if mode == "knn_novelty" and (archive is None or len(archive) == 0):
        run_steps = 0

    pick = select and use_acq
    if pick:
        li_q = unc.level_index(h_min)
        best_s = query_score(unc, x, li_q)
        best = x.clone()
        best_walk = walk.clone()

    fixed = None
    if mode == "random_direction":
        fixed = torch.randn_like(x)
        fixed = fixed / fixed.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    lo, hi = math.log(max(h_min, 1e-6)), math.log(max(h_max, 1e-6))
    ratios = []
    for k in range(run_steps):
        if mode == "random_direction":
            d = fixed
        elif mode == "knn_novelty":
            d = knn_direction(x, archive, knn)
        else:
            h = math.exp(hi + (lo - hi) * k / max(steps - 1, 1))
            v_plus = None
            if beta > 0:
                with torch.no_grad():
                    d2 = torch.cdist(x, anchor) ** 2
                    w = torch.softmax(-d2 / (2.0 * h * h), dim=1)
                    v_plus = w @ anchor - x
            if use_acq:
                li = unc.level_index(h)
                with torch.no_grad():
                    s = unc.variance(anchor, li).mean().clamp_min(1e-12)
                g = unc.variance_grad(x, li) / s
                if v_plus is None:
                    d = g
                else:
                    acq = (h * h / beta) * g
                    ratios.append(float(
                        acq.norm(dim=-1).mean()
                        / v_plus.norm(dim=-1).mean().clamp_min(1e-12)
                    ))
                    d = v_plus + acq
            else:
                d = v_plus

        d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        prev = x
        x = x + step_size * d
        if noise > 0 and mode == "occupancy":
            x = x + noise * torch.randn_like(x)
        x = project(x)
        walk = walk + (x - prev).norm(dim=-1)
        if pick:
            s_k = query_score(unc, x, li_q)
            up = s_k > best_s
            best = torch.where(up[:, None], x, best)
            best_s = torch.where(up, s_k, best_s)
            best_walk = torch.where(up, walk, best_walk)

    if pick:
        x, walk = best, best_walk
    if record is not None:
        q = torch.quantile(walk, torch.tensor([0.5, 0.9], device=walk.device))
        record["seed"] = seed.detach()
        record["path"] = walk.detach()
        record["travel"] = float(walk.mean())
        record["travel_q50"] = float(q[0])
        record["travel_q90"] = float(q[1])
        record["at_seed"] = float((walk == 0).float().mean())
        if ratios:
            record["acq_ratio"] = sum(ratios) / len(ratios)
    return x.detach()


# ---------------------------------------------------------------------------
# Domain
# ---------------------------------------------------------------------------

CELL, BASE_HALF, THRESH = 0.0625, 3.5, 0.01
TOY_DIAMETER = 2.0 * BASE_HALF * math.sqrt(2.0)

DATA_MEAN = torch.tensor([-1.0, 1.5])
DATA_STD = 0.1


def validity(xy: torch.Tensor, gap: float = 0.0) -> torch.Tensor:
    x = xy[:, 0] + 0.5
    y = xy[:, 1]

    top = (x >= -2) & (x <= 1) & (y >= 1) & (y <= 2)
    middle = (x >= -2) & (x <= -1) & (y >= -1) & (y <= 1)
    bottom = (x >= -2) & (x <= 3) & (y >= -2) & (y <= -1)
    island = (x >= -1) & (x <= 1) & (y >= 2 + gap) & (y <= 3 + gap)

    return (top | middle | bottom | island).bool()


def pretrain_data(n: int, device=None, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    d = DATA_MEAN.unsqueeze(0) + DATA_STD * torch.randn(n, 2, generator=g)
    return d.to(device) if device is not None else d


def grid_bounds(gap):
    half = CELL * math.ceil((BASE_HALF + float(gap)) / CELL - 1e-9)
    bins = int(round(2 * half / CELL))
    return -half, half, bins


def build_grid(gap):
    lo, hi, bins = grid_bounds(gap)
    e = np.linspace(lo, hi, bins + 1)
    c = 0.5 * (e[:-1] + e[1:])
    X, Y = np.meshgrid(c, c, indexing="ij")
    pts = torch.tensor(np.stack([X.ravel(), Y.ravel()], -1), dtype=torch.float32)
    V = validity(pts, gap).numpy().reshape(X.shape)
    island = (X + 0.5 >= -1) & (X + 0.5 <= 1) & (Y >= 2 + gap) & (Y <= 3 + gap)
    return X, Y, V, island & V, V & ~island


def sample_counts(points, V, lo, hi, bins):
    """Counts of the finite samples on the grid, their number, and the fraction of them on the
    valid set."""
    points = points[np.isfinite(points).all(axis=1)]
    counts, _, _ = np.histogram2d(
        points[:, 0], points[:, 1], bins=bins, range=[[lo, hi], [lo, hi]],
    )
    if len(points) == 0:
        return counts, 0, 0.0
    span = hi - lo
    inside = (points >= lo).all(axis=1) & (points <= hi).all(axis=1)
    ix = np.clip(((points[:, 0] - lo) / span * bins).astype(np.int64), 0, bins - 1)
    iy = np.clip(((points[:, 1] - lo) / span * bins).astype(np.int64), 0, bins - 1)
    sval = float(np.where(inside, V[ix, iy], False).sum()) / len(points)
    return counts, len(points), sval


def support_density(counts, n, lo, hi):
    """Density on the grid over all n samples, so mass outside the grid lowers it."""
    cell = (hi - lo) / counts.shape[0]
    return counts / (max(n, 1) * cell * cell)


def support_metrics(H, sval, V, island, main, thresh=THRESH):
    sup = H >= thresh
    return {
        "cov": float((sup & V).sum() / max(V.sum(), 1)),
        "val": float((sup & V).sum() / max(sup.sum(), 1)),
        "main": float((sup & main).sum() / max(main.sum(), 1)),
        "island": float((sup & island).sum() / max(island.sum(), 1)),
        "sample_val": sval,
    }


def score(points, V, island, main, lo, hi, bins, thresh=THRESH):
    counts, n, sval = sample_counts(points, V, lo, hi, bins)
    return support_metrics(support_density(counts, n, lo, hi), sval, V, island, main, thresh)


def _get(args, key, default=None):
    if isinstance(args, dict):
        return args.get(key, default)
    return getattr(args, key, default)


class Domain:
    dim = 2
    scale = 1.0

    def pretrain_data(self, n, device, seed):
        raise NotImplementedError

    def verify(self, x):
        raise NotImplementedError

    def project(self, x):
        return x

    def metrics(self, pts, thresh=THRESH):
        raise NotImplementedError


class ToyDomain(Domain):
    dim = 2
    scale = 1.0

    def __init__(self, gap=0.0, device=None, box=0.0):
        self.gap = float(gap)
        self.dev = device
        self.X, self.Y, self.V, self.island, self.main = build_grid(self.gap)
        self.lo, self.hi, self.bins = grid_bounds(self.gap)
        self.box = max(float(box), self.hi)

    def pretrain_data(self, n, device, seed):
        return pretrain_data(n, device=device, seed=seed)

    def verify(self, x):
        return validity(x.detach().cpu(), self.gap).to(x.device)

    def project(self, x):
        return x.clamp(-self.box, self.box)

    def in_component(self, x):
        p = x.detach()
        a = p[:, 0] + 0.5
        b = p[:, 1]
        return (a >= -1) & (a <= 1) & (b >= 2 + self.gap) & (b <= 3 + self.gap)

    def metrics(self, pts, thresh=THRESH):
        if torch.is_tensor(pts):
            pts = pts.detach().cpu().numpy()
        return score(pts, self.V, self.island, self.main,
                     self.lo, self.hi, self.bins, thresh=thresh)


def build_domain(args, device):
    name = _get(args, "domain", "toy") or "toy"
    if name == "toy":
        return ToyDomain(gap=float(_get(args, "gap", 0.0) or 0.0), device=device,
                         box=float(_get(args, "box", 0.0) or 0.0))
    raise ValueError(f"unknown domain: {name}")

def auto_lengthscale(dom, base=0.1):
    return base * dom.scale