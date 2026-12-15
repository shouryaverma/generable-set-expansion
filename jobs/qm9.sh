#!/usr/bin/env bash
# QM9 with the drifting generator distilled from the QM9 flow (assets/distilled.pt) and its
# few-step sampler. Runs are qm9_<arm>_s<seed> at 4 steps, and the method has no arm token. The
# method queries through the probe with query selection and fits with the rejections in the
# mixture. Every arm starts from the distilled generator, queries the same sampler, trains every
# round and carries the same anchor. Rec-F queries the model's own samples and uses no
# rejections. The flow arms step at lr 2e-5, the step of a flow-matching fine-tune. Each run
# saves the valid molecules it queried in queries.pkl. One run at a time, about 12 GB.
# The steps stage trains and queries at k steps and names its runs <paradigm>_n<k>_s<seed>.
#   bash jobs/qm9.sh archive [tag]             moves the runs of earlier code into experiments/qm9/<tag>, old by default
#   bash jobs/qm9.sh archive_paradigms <tag>   moves the Priming and flow runs into experiments/qm9/<tag>
#   bash jobs/qm9.sh validate                  seed 0 of the method and Rec-F for drift, Priming and flow
#   bash jobs/qm9.sh validate_paradigms        seed 0 of the method and Rec-F for flow and Priming
#   bash jobs/qm9.sh nfield                    seed 0 of the method and Rec-F for drift with a field of 128 generated samples
#   bash jobs/qm9.sh pair <seed>               the method and Rec-F for drift at one seed
#   bash jobs/qm9.sh factorial                 Rec-F, Rec-F + mixture, no mixture, endpoint and the method, seeds 0-2, one seed at a time
#   bash jobs/qm9.sh paradigms                 flow and Priming, the method and Rec-F, seeds 0-2
#   bash jobs/qm9.sh flow [seed]               flow, the method and Rec-F, seed 0 by default
#   bash jobs/qm9.sh steps <paradigm:k[:seed]> ...   the method and Rec-F of drift, prime or flow at k steps, one pair per argument, seed 0 by default
#   bash jobs/qm9.sh actflow                   released ActFlow at w=10, seeds 0-2
#   bash jobs/qm9.sh score                     matched-compute scoring at 1 and 4 steps, ActFlow also at 100
#   bash jobs/qm9.sh score_nfield              the same scoring of the nfield runs
#   bash jobs/qm9.sh score_paradigms           the same scoring of the Priming and flow runs
#   bash jobs/qm9.sh score_steps <paradigm>    scoring of the step runs of drift, prime or flow at 1 to 4 steps
#   bash jobs/qm9.sh reach                     clusters found by the queries of every run that saved them
# Never overwrite this file while a stage is running: bash reads it as it executes.
set -euo pipefail
source "$(dirname "$0")/common.sh"
STAGE=${1:?stage}
Q=$EXP/qm9; A=$Q/assets; R=$EXP/results/qm9
FLOW="$PY -m expanse.run_qm9_flow"
QM="--load $A/distilled.pt --distill_pool_cache $A/qm9_pool_200k.pt --ref_pool $A/qm9_pool_200k.pt --ref_cache $A/ref_r0.6.pkl --ref_radius 0.6 --feature_scale 0.4604 --num_iters 200 --samples_per_iter 64 --expand_nfe 4 --query_nfe 4 --ckpt_every 50 --lr 1e-4 --lengthscale_base 0.18 --probe_steps 10"
SEL="--probe_select"
AFQ="--gp_kernel linear --feat_timestep 0.9 --dps_weight 10 --num_iters 200 --samples_per_iter 64 --sample_batch_size 64 --num_steps 100 --ft_min_dataset_size 4096 --ft_steps 50 --ft_batch_size 64 --ft_accumulate_steps 1 --ft_lr 1e-4 --mol_geometry_opt mmff --eval_samples 0 --no_visualize --ckpt_every 50"

drift_arms() {
  local s=$1
  echo "$Q/qm9_s$s $FLOW --seed $s $QM $SEL"
  echo "$Q/qm9_rec_s$s $FLOW --seed $s $QM --no_uncertainty --gamma_max 0"
}

flow_arms() {
  local s=$1
  echo "$Q/flow_s$s $FLOW --seed $s $QM $SEL --consolidation flow --lr 2e-5"
  echo "$Q/flow_rec_s$s $FLOW --seed $s $QM --no_uncertainty --gamma_max 0 --consolidation flow --lr 2e-5"
}

prime_arms() {
  local s=$1
  echo "$Q/prime_s$s $FLOW --seed $s $QM $SEL --consolidation priming"
  echo "$Q/prime_rec_s$s $FLOW --seed $s $QM --no_uncertainty --gamma_max 0 --consolidation priming"
}

paradigm_arms() {
  flow_arms $1
  prime_arms $1
}

step_arms() {
  local p=$1 k=$2 s=$3 st
  st="--expand_nfe $k --query_nfe $k"
  case $p in
  drift)
    echo "$Q/drift_n${k}_s$s $FLOW --seed $s $QM $st $SEL"
    echo "$Q/drift_rec_n${k}_s$s $FLOW --seed $s $QM $st --no_uncertainty --gamma_max 0" ;;
  prime)
    echo "$Q/prime_n${k}_s$s $FLOW --seed $s $QM $st $SEL --consolidation priming"
    echo "$Q/prime_rec_n${k}_s$s $FLOW --seed $s $QM $st --no_uncertainty --gamma_max 0 --consolidation priming" ;;
  flow)
    echo "$Q/flow_n${k}_s$s $FLOW --seed $s $QM $st $SEL --consolidation flow --lr 2e-5"
    echo "$Q/flow_rec_n${k}_s$s $FLOW --seed $s $QM $st --no_uncertainty --gamma_max 0 --consolidation flow --lr 2e-5" ;;
  *) echo "unknown paradigm $p" >&2; return 1 ;;
  esac
}

case $STAGE in
archive)
  TAG=${2:-old}
  mkdir -p $Q/$TAG
  shopt -s nullglob
  for d in $Q/qm9_* $Q/qm9n_* $Q/prime_* $Q/flow_*; do mv "$d" $Q/$TAG/; done
  echo "moved earlier runs to $Q/$TAG" ;;
archive_paradigms)
  TAG=${2:?tag}
  mkdir -p $Q/$TAG
  shopt -s nullglob
  for d in $Q/prime_* $Q/flow_*; do mv "$d" $Q/$TAG/; done
  echo "moved the Priming and flow runs to $Q/$TAG" ;;
validate)
  { drift_arms 0; paradigm_arms 0; } | PAR=1 queue ;;
validate_paradigms)
  paradigm_arms 0 | PAR=1 queue ;;
nfield)
  grep -q n_grad "$(dirname "$0")/../expanse/core.py" || { echo "expanse/core.py lacks n_grad, apply the n_field edits first"; exit 1; }
  { echo "$Q/qm9n_s0 $FLOW --seed 0 $QM $SEL --n_field 128"
    echo "$Q/qm9n_rec_s0 $FLOW --seed 0 $QM --no_uncertainty --gamma_max 0 --n_field 128"
  } | PAR=1 queue ;;
pair)
  drift_arms ${2:?seed} | PAR=1 queue ;;
factorial)
  for s in 0 1 2; do
    echo "$Q/qm9_rec_s$s $FLOW --seed $s $QM --no_uncertainty --gamma_max 0"
    echo "$Q/qm9_recmix_s$s $FLOW --seed $s $QM --no_uncertainty"
    echo "$Q/qm9_probe_s$s $FLOW --seed $s $QM $SEL --gamma_max 0"
    echo "$Q/qm9_end_s$s $FLOW --seed $s $QM"
    echo "$Q/qm9_s$s $FLOW --seed $s $QM $SEL"
  done | PAR=1 queue ;;
paradigms)
  for s in 0 1 2; do paradigm_arms $s; done | PAR=1 queue ;;
flow)
  flow_arms ${2:-0} | PAR=1 queue ;;
steps)
  shift
  [ $# -gt 0 ] || { echo "usage: steps paradigm:k[:seed] ..."; exit 2; }
  for t in "$@"; do
    IFS=: read -r p k s <<< "$t"
    step_arms "$p" "$k" "${s:-0}"
  done | PAR=1 queue ;;
actflow)
  for s in 0 1 2; do
    echo "$Q/af_w10_s$s $PY -m adm.task_agnostic qm9 gp --seed $s $AFQ"
  done | PAR=1 queue ;;
score)
  mkdir -p $R
  SC="$PY -m expanse.evaluate_qm9 score --nfe_budget 16000"
  $SC --nfe 1,4 --teacher --out $R/qm9_budget.json --dirs $(finished $Q/qm9_*s*)
  $SC --nfe 1,4,100 --out $R/qm9_budget_af.json --actflow_dirs $(finished $Q/af_*_s*) ;;
score_nfield)
  mkdir -p $R
  $PY -m expanse.evaluate_qm9 score --nfe_budget 16000 --nfe 1,4 --out $R/qm9_budget_nfield.json --dirs $(finished $Q/qm9n_*s*) ;;
score_paradigms)
  mkdir -p $R
  $PY -m expanse.evaluate_qm9 score --nfe_budget 16000 --nfe 1,4 --out $R/qm9_budget_paradigms.json --dirs $(finished $Q/prime_s* $Q/prime_rec_s* $Q/flow_s* $Q/flow_rec_s*) ;;
score_steps)
  P=${2:?paradigm}
  mkdir -p $R
  case $P in
  drift) D=$(finished $Q/drift_n*_s* $Q/drift_rec_n*_s* $Q/qm9n_*s*) ;;
  prime) D=$(finished $Q/prime_n*_s* $Q/prime_rec_n*_s* $Q/prime_s0 $Q/prime_rec_s0) ;;
  flow) D=$(finished $Q/flow_n*_s* $Q/flow_rec_n*_s* $Q/flow_v1/flow_s0 $Q/flow_v1/flow_rec_s0) ;;
  *) echo "unknown paradigm $P"; exit 2 ;;
  esac
  $PY -m expanse.evaluate_qm9 score --nfe_budget 16000 --nfe 1,2,3,4 --out $R/qm9_budget_steps_$P.json --dirs $D ;;
reach)
  $PY -m expanse.evaluate_qm9 reach --dirs $(finished $Q/qm9_*s* $Q/qm9n_*s* $Q/drift_*s* $Q/prime_*s* $Q/flow_*s*) ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac