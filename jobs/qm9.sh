#!/usr/bin/env bash
# QM9 with the drifting generator distilled from the QM9 flow (assets/distilled.pt) and its
# 4-step sampler. Runs are qm9_<arm>_s<seed>; the method, probe plus mixture, has no arm token.
# Every arm queries the same 4-step sampler, draws molecule sizes from the model, and trains
# every round. One run at a time, about 22.5 GB.
#   bash jobs/qm9.sh factorial   Rec-F, Rec-F + mixture, probe, probe + mixture, seeds 0-2, one seed at a time
#   bash jobs/qm9.sh actflow     released ActFlow and its uncertainty-free baseline, seeds 0-2
#   bash jobs/qm9.sh score       matched-compute scoring at 1 and 4 steps, ActFlow also at 100
# Never overwrite this file while a stage is running: bash reads it as it executes.
set -euo pipefail
source "$(dirname "$0")/common.sh"
STAGE=${1:?stage}
Q=$EXP/qm9; A=$Q/assets; R=$EXP/results/qm9
FLOW="$PY -m expanse.run_qm9_flow"
QM="--load $A/distilled.pt --distill_pool_cache $A/qm9_pool_200k.pt --ref_pool $A/qm9_pool_200k.pt --ref_cache $A/ref_r0.6.pkl --ref_radius 0.6 --feature_scale 0.4604 --num_iters 200 --samples_per_iter 64 --expand_nfe 4 --query_nfe 4 --min_probe_valid 0 --ckpt_every 50"
AFQ="--gp_kernel linear --feat_timestep 0.9 --dps_weight 10 --num_iters 200 --samples_per_iter 64 --sample_batch_size 64 --num_steps 100 --ft_min_dataset_size 4096 --ft_steps 50 --ft_batch_size 64 --ft_accumulate_steps 1 --ft_lr 1e-4 --mol_geometry_opt mmff --eval_samples 0 --no_visualize --ckpt_every 50"

case $STAGE in
factorial)
  for s in 0 1 2; do
    echo "$Q/qm9_rec_s$s $FLOW --seed $s $QM --no_uncertainty --gamma_max 0"
    echo "$Q/qm9_recmix_s$s $FLOW --seed $s $QM --no_uncertainty"
    echo "$Q/qm9_probe_s$s $FLOW --seed $s $QM --gamma_max 0"
    echo "$Q/qm9_s$s $FLOW --seed $s $QM"
  done | PAR=1 queue ;;
actflow)
  for s in 0 1 2; do
    echo "$Q/af_w10_s$s $PY -m adm.task_agnostic qm9 gp --seed $s $AFQ"
    echo "$Q/af_rec_s$s $PY -m adm.task_agnostic qm9 gp --seed $s $AFQ --no_uncertainty"
  done | PAR=1 queue ;;
score)
  mkdir -p $R
  SC="$PY -m expanse.evaluate_qm9 score --nfe_budget 16000"
  $SC --nfe 1,4 --teacher --out $R/qm9_budget.json --dirs $(finished $Q/qm9_*s*)
  $SC --nfe 1,4,100 --out $R/qm9_budget_af.json --actflow_dirs $(finished $Q/af_*_s*) ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac