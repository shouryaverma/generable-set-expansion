# Generable Set Expansion

A pretrained generator produces samples only from its generable set. Given a black-box verifier that labels any design valid or invalid, this repository grows the generable set toward the whole valid set, including regions disconnected from the training data, in few sampling steps.

## Method

One probe serves every generative paradigm: flow matching at 1, 10 and 100 steps, one-step drifting and one-step Priming.

- **Probe.** Seeds are the generator's own samples plus Gaussian noise. Each seed takes up to 130 unit steps of size 0.05 up the variance of a posterior over past queries, with the bandwidth annealed from 1.0 to 0.1, and stops moving once it reaches space no query has covered. With `--probe_select` the query is the point on the path, seed included, with the largest variance times the upper confidence bound on validity. Without it the query is the end of the path.
- **Posterior.** At bandwidth h, with S(x) the Gaussian kernel summed over every past query, the variance is noise / (noise + S(x)) and the mean is the kernel-weighted mean of the verifier labels, shrunk toward 0 by the same factor. Far from every query the variance is exactly 1 at every bandwidth and for any number of queries, and an evaluation costs time linear in the number of queries.
- **Consolidation.** Each paradigm fits the thinned buffer of verified designs with its own update, giving every verified design equal mass, and uses rejected designs where its update acts locally. Drifting uses its loss with a mixture of rejections, Priming uses unbalanced optimal transport, and flow uses flow matching with minibatch optimal transport coupling and no rejections.

## Layout

| Path | Contents |
|---|---|
| `adm/` | ActFlow: the released method, problem setups (2D benchmark, QM9), uncertainty estimators and fine-tuning baselines |
| `expanse/core.py` | Generators, drifting and Priming losses, query posterior, probe, 2D benchmark domain and scoring |
| `expanse/run.py` | Drifting and Priming loop on the 2D benchmark |
| `expanse/core_qm9.py`, `expanse/run_qm9_flow.py` | QM9 probe and loop |
| `expanse/baselines.py` | VSD and GenBO |
| `expanse/evaluate.py`, `expanse/evaluate_qm9.py`, `expanse/dump_numbers.py` | Scoring |
| `expanse/figures.py`, `expanse/figures_toy.py`, `expanse/figures_qm9.py` | Figures |
| `expanse/capture.py`, `expanse/timing.py` | Capture analysis and sampling throughput |
| `jobs/toy.sh` | 2D benchmark, one stage per figure |
| `jobs/qm9.sh` | QM9: `factorial`, `actflow`, `score` |
| `jobs/smoke.sh` | Short runs of every entry point |
| `jobs/common.sh` | Run queue shared by the job scripts |
| `third_party/dgl_build/` | Build of DGL 2.5 against torch 2.7.1 for the local GPU |

## Requirements

- Linux x86-64 with an NVIDIA GPU and a CUDA 12 driver. No system CUDA toolkit is needed: DGL builds with the CUDA 12.9 toolchain of its own environment.
- [pixi](https://pixi.sh).
- diffusiongym 2.0.1, placed next to this repository so that `../diffusiongym` exists.
- GPU memory: the 2D benchmark fits in 16 GB. QM9 needs about 23 GB.

## Installation

```bash
cd third_party/dgl_build && pixi run build && cd ../..   # DGL wheel for the local GPU, into third_party/wheels/
pixi install --frozen                                     # environment from the lockfile
bash jobs/smoke.sh                                        # every entry point for a few iterations
```

The DGL build targets the local GPU. `CUDA_ARCHS="89 120"` builds one wheel for both the RTX 4090 and the RTX 5070 Ti, and `CUDA_HOME` selects a different CUDA 12 toolkit.

## Running

All commands run from the repository root. Runs go to `experiments/`, logs to `logs/` and figures to `figures/`.

```bash
bash jobs/toy.sh pretrain        # drifting and Priming generators, run first
bash jobs/toy.sh <stage>         # every stage is listed in the header of jobs/toy.sh
DRY=1 bash jobs/toy.sh <stage>   # print the runs of a stage without running them
PAR=1 bash jobs/toy.sh <stage>   # runs at a time, default 1
bash jobs/qm9.sh factorial       # QM9, needs the assets in experiments/qm9/assets/
```

Runs are named `<paradigm>_<arm>_gap<gap>_s<seed>`, where the paradigm is `drift`, `priming`, `flow1`, `flow10`, `flow100` or `af` (ActFlow) and the paradigm's own method has no arm. A finished run is skipped when its stage runs again.

## Scoring

Coverage at threshold tau is the fraction of valid grid cells where the model density is at least tau. The density divides by every sample, so mass a model places outside the grid lowers its density inside. Component coverage is the same fraction over the disconnected component.

Numbers and figures, on CPU:

```bash
CUDA_VISIBLE_DEVICES="" pixi run --frozen --no-install python -m expanse.dump_numbers all
CUDA_VISIBLE_DEVICES="" pixi run --frozen --no-install python -m expanse.figures_toy all
```

## Attribution

`adm/` is adapted from ActFlow (Active Flow Expansion) by Cristian Perez Jensen, Riccardo De Santi and coauthors, [riccardodesanti/active_flow_expansion](https://github.com/riccardodesanti/active_flow_expansion).
