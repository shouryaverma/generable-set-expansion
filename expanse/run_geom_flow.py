"""
GEOM-Drugs with the drifting generator distilled from the GEOM-Drugs flow. The loop is the QM9 loop
(run_qm9_flow) on the GEOM domain. The atom count is capped at n_max, the probe runs in chunks, the
drifting step draws fewer generated samples for larger molecules so that memory stays at the level
measured for 16 molecules of 43 atoms, and block widths come from the tensors.

python -m expanse.run_geom_flow --dir DIR --measure_scale     prints the feature scale and exits
"""
import numpy as np
import torch
import yaml

from adm.setups.molecules import truncate_sizes
from diffusiongym.molecules import GEOMBaseModel
from expanse.core import VerifierPosterior
from expanse.core_geom import (GEOMDomain, block_slices, flatten_batch, frontier_probe_geom,
                               make_generator)
from expanse.core_qm9 import batch_shape
from expanse.run_qm9_flow import FlowLoop, _ProbeSample, build_parser, setup_logger


class GeomLoop(FlowLoop):

    def __init__(self, a, dev):
        self.a, self.dev = a, dev
        self.dom = GEOMDomain(dev, n_max=a.n_max, feat_timestep=a.feat_timestep,
                              geometry_opt=a.mol_geometry_opt)
        self.gen = make_generator(self.dom.base)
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
        if a.ref_pool:
            self.dom.build_reference(a.ref_pool, n=a.ref_n, radius=a.ref_radius,
                                     cache=a.ref_cache)

    def sample(self, n, alpha=1.0, guided=False):
        a = self.a
        self.probe_rec = {}
        if guided:
            na = int(self.dom.sample_n_atoms(1).reshape(-1)[0])
            n_atoms = torch.full((n,), na, dtype=torch.long, device=self.dev)
            x0, kw = frontier_probe_geom(
                self, n, a.probe_steps, a.probe_step, a.probe_seed_h,
                h_max=a.probe_h_max, h_min=a.probe_h_min, alpha=alpha, n_atoms=n_atoms,
                select=a.probe_select, record=self.probe_rec, chunk=a.probe_chunk,
                ref_atoms=a.ref_atoms,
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

    def teacher_model(self):
        teacher = GEOMBaseModel(device=self.dev)
        truncate_sizes(teacher, self.a.n_max)
        return teacher

    def n_gen_for(self, k):
        """The number of generated samples shrinks with the square of the atom count above
        ref_atoms, which keeps memory at the level measured for 16 molecules of 43 atoms."""
        a = self.a
        return max(2, min(a.n_gen, int(a.n_gen * (a.ref_atoms / k) ** 2)))

    def flatten(self, x):
        return flatten_batch(x)

    def slices(self, x):
        n, m_upper = batch_shape(x)
        return block_slices(x, n, m_upper)


def main():
    p = build_parser()
    p.add_argument("--n_max", type=int, default=50)
    p.set_defaults(probe_chunk=16, ref_radius=0.8, distill_pool_batch=128)
    p.add_argument("--ref_atoms", type=int, default=43)
    p.add_argument("--measure_scale", action="store_true")
    a = p.parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)
    (a.dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(a.dir / "args.yaml", "w") as f:
        yaml.safe_dump({k: (str(v) if not isinstance(v, (int, float, str, bool, type(None)))
                            else v) for k, v in vars(a).items()}, f)
    logger = setup_logger(a.dir, a.verbose)
    logger.info(f"device={dev}")
    if a.measure_scale:
        dom = GEOMDomain(dev, n_max=a.n_max, feat_timestep=a.feat_timestep,
                         geometry_opt=a.mol_geometry_opt)
        s = dom.feature_scale(n=a.scale_samples, batch_size=a.eval_batch_size,
                              num_steps=a.num_steps)
        logger.info("feature scale %.4f over %d samples" % (s, a.scale_samples))
        return
    GeomLoop(a, dev).run(logger)


if __name__ == "__main__":
    main()