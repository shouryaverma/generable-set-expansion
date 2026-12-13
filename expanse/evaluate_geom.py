'''
Scores the GEOM-Drugs arms at a matched compute budget with the scorer of evaluate_qm9 on the
GEOM domain. Every cell spends the same number of network evaluations, so the draw count is
n_draw = nfe_budget // nfe. The ckpt_0 checkpoints of drifting runs are skipped, the figures take
iteration 0 from pretrained.pt.

python -m expanse.evaluate_geom --teacher \
    --dirs experiments/geom/geom_{,rec_,end_,probe_,recmix_}s{0,1,2}
python -m expanse.evaluate_geom --out experiments/results/geom/geom_budget_af.json \
    --nfe 4,100 --actflow_dirs experiments/geom/af_w10_s{0,1,2}
'''
import argparse

from adm.setups.molecules import truncate_sizes
from diffusiongym.molecules import GEOMBaseModel
from expanse.core_geom import GEOMDomain, make_generator
from expanse.evaluate_qm9 import score, score_parser


class GeomTask:

    def domain(self, a, dev):
        return GEOMDomain(dev, n_max=a.n_max, feat_timestep=0.9,
                          geometry_opt=a.mol_geometry_opt)

    def generator(self, dom):
        return make_generator(dom.base)

    def base_model(self, a, dev):
        m = GEOMBaseModel(device=dev)
        truncate_sizes(m, a.n_max)
        return m


def main():
    p = argparse.ArgumentParser(prog="python -m expanse.evaluate_geom")
    score_parser(p)
    p.add_argument("--n_max", type=int, default=50)
    p.set_defaults(out="experiments/results/geom/geom_budget.json",
                   nfe="1,4", nfe_budget=16000, batch=16,
                   ref_pool="experiments/geom/assets/geom_pool.pt",
                   ref_cache="experiments/geom/assets/ref_r0.8.pkl",
                   ref_radius=0.8, fix_n="100,200,400")
    a = p.parse_args()
    score(a, GeomTask())


if __name__ == "__main__":
    main()
