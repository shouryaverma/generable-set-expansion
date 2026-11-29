# Generable Set Expansion

A pretrained generator produces samples only from its generable set. Given a black-box verifier that labels any design valid or invalid, this repository grows the generable set toward the whole valid set, including regions disconnected from the training data, in few sampling steps. One shared probe proposes the queries for every generative paradigm: flow matching at 1, 10 and 100 steps, one-step drifting and one-step Priming. Each paradigm then fits the thinned verified buffer with its own update.

## Layout

| Path | Contents |
|---|---|
| `adm/` | ActFlow: the released method, problem setups (2D benchmark, QM9), uncertainty estimators and fine-tuning baselines |
| `expanse/` | The method: `core.py` (generators, drifting and Priming losses, verifier posterior, probe, 2D domain), `run.py` (drifting and Priming loop), `run_qm9_flow.py` and `core_qm9.py` (QM9), `baselines.py` (VSD, GenBO), scoring, figures and analysis |
| `jobs/` | `toy.sh` (2D benchmark, one stage per figure), `qm9.sh` (QM9), `common.sh` (queue shared by both) |
| `third_party/dgl_build/` | Build of DGL 2.5 against torch 2.7.1 for the local GPU |

## Installation

Linux x86-64 with an NVIDIA GPU, a CUDA 12 driver and a CUDA 12 toolkit (`nvcc`, used only to build DGL), and [pixi](https://pixi.sh).

1. Place [diffusiongym](https://github.com/cristianpjensen/diffusiongym) (2.0.1) next to this repository, so that `../diffusiongym` exists.
2. Build DGL for the local GPU. The wheel goes to `third_party/wheels/`.
   ```bash
   cd third_party/dgl_build && pixi run build && cd ../..
   ```
   `CUDA_ARCHS="89 120"` builds one wheel for both the RTX 4090 and the RTX 5070 Ti. `CUDA_HOME` selects the toolkit.
3. Install the environment from the lockfile.
   ```bash
   pixi install --frozen
   ```

## Running

All commands run from the repository root. Runs go to `experiments/`, logs to `logs/` and figures to `figures/`.

```bash
bash jobs/toy.sh pretrain        # drifting and Priming generators
bash jobs/toy.sh <stage>         # see the header of jobs/toy.sh for every stage
DRY=1 bash jobs/toy.sh <stage>   # print the runs of a stage without running them
PAR=1 bash jobs/toy.sh <stage>   # runs at a time, default 1
```

A finished run is skipped when its stage runs again. QM9 needs the distilled generator and reference pools in `experiments/qm9/assets/`.

Numbers and figures, on CPU:

```bash
CUDA_VISIBLE_DEVICES="" pixi run --frozen --no-install python -m expanse.dump_numbers all
CUDA_VISIBLE_DEVICES="" pixi run --frozen --no-install python -m expanse.figures_toy all
```

## Attribution

`adm/` comes from ActFlow (Active Flow Expansion) by Cristian Perez Jensen, Riccardo De Santi and coauthors, [riccardodesanti/active_flow_expansion](https://github.com/riccardodesanti/active_flow_expansion). Its commit history is kept in this repository.