#!/usr/bin/env bash
# GEOM-Drugs with the drifting generator distilled from the GEOM-Drugs flow, molecules of at most
# 50 atoms. Runs are geom_<arm>_s<seed> and the arms are those of jobs/qm9.sh. One run at a time.
#   bash jobs/geom.sh anchor      the first 4000 pairs of the teacher pool, which loop runs load as their
#                                 anchor set instead of the full pool (10 GB of RAM per process)
#   bash jobs/geom.sh distill     distills the few-step generator from the pool and copies the best
#                                 checkpoint to assets/distilled.pt
#   bash jobs/geom.sh distill_pools  distills from the pool subsets of expanse/pool_subsets (5k, match,
#                                 valid) into assets/distilled_<name>.pt and leaves distilled.pt alone
#   bash jobs/geom.sh pool_test   4-step validity of distilled.pt and of the three subset students
#   bash jobs/geom.sh archive     moves the runs of earlier code into experiments/geom/old
#   bash jobs/geom.sh validate    seed 0 of the method and Rec-F for drift, Priming and flow
#   bash jobs/geom.sh factorial   the method, Rec-F, endpoint, no mixture and Rec-F + mixture, seeds 0-2
#   bash jobs/geom.sh paradigms   Priming and flow, the method and Rec-F, seeds 0-2
# Never overwrite this file while a stage is running: bash reads it as it executes.
set -euo pipefail
source "$(dirname "$0")/common.sh"
STAGE=${1:?stage}
G=$EXP/geom; A=$G/assets
FLOW="$PY -m expanse.run_geom_flow"
SCALE=0.2969
DISTILL="--distill_steps 200000 --distill_pool 20000 --distill_pool_cache $A/geom_pool.pt --distill_batch 64 --distill_eval_every 2000 --distill_nfe_eval 1,4 --distill_val_frac 0.02 --distill_val_batches 60 --distill_patience 10 --distill_min_delta 0.002 --distill_t_power 2.0 --distill_t_zero_frac 0.25 --eval_valid 100 --eval_batch_size 16 --lr 1e-4 --n_anchor 0 --anchor_weight 0 --num_iters 0 --feature_scale $SCALE"
GM="--load $A/distilled.pt --distill_pool_cache $A/geom_pool_4k.pt --ref_pool $A/geom_pool.pt --ref_cache $A/ref_r0.8.pkl --ref_radius 0.8 --feature_scale $SCALE --num_iters 200 --samples_per_iter 64 --expand_nfe 4 --query_nfe 4 --ckpt_every 50 --eval_valid 100 --eval_every 50 --eval_batch_size 16 --lr 1e-4"
GF="--distill_pool_cache $A/geom_pool_4k.pt --ref_pool $A/geom_pool.pt --ref_cache $A/ref_r0.8.pkl --ref_radius 0.8 --feature_scale $SCALE --num_iters 200 --samples_per_iter 64 --expand_nfe 4 --query_nfe 4 --ckpt_every 50 --eval_valid 100 --eval_every 50 --eval_batch_size 16 --anchor_weight 0 --gamma_max 0 --lr 1e-4"
SEL="--probe_select"

drift_arms() {
  local s=$1
  echo "$G/geom_s$s $FLOW --seed $s $GM $SEL"
  echo "$G/geom_rec_s$s $FLOW --seed $s $GM --no_uncertainty --gamma_max 0"
}

paradigm_arms() {
  local s=$1
  echo "$G/geom_prime_s$s $FLOW --seed $s $GM $SEL --consolidation priming"
  echo "$G/geom_prime_rec_s$s $FLOW --seed $s $GM --no_uncertainty --gamma_max 0 --consolidation priming"
  echo "$G/geom_flow_s$s $FLOW --seed $s $GF $SEL --consolidation flow"
  echo "$G/geom_flow_rec_s$s $FLOW --seed $s $GF --no_uncertainty --consolidation flow"
}

case $STAGE in
anchor)
  if [ -f $A/geom_pool_4k.pt ]; then echo "skip geom_pool_4k.pt"; exit 0; fi
  $PY -c "import torch; torch.save(torch.load('$A/geom_pool.pt', weights_only=False)[:4000], '$A/geom_pool_4k.pt.part')"
  mv $A/geom_pool_4k.pt.part $A/geom_pool_4k.pt
  echo "wrote $A/geom_pool_4k.pt" ;;
distill)
  echo "$G/distill $FLOW --seed 0 $DISTILL" | PAR=1 queue
  cp $G/distill/checkpoints/distilled.pt $A/distilled.pt
  echo "wrote $A/distilled.pt" ;;
distill_pools)
  for n in 5k match valid; do
    k=$(cat $A/geom_pool_$n.n)
    echo "$G/distill_$n $FLOW --seed 0 $DISTILL --distill_pool $k --distill_pool_cache $A/geom_pool_$n.pt"
  done | PAR=1 queue
  for n in 5k match valid; do cp $G/distill_$n/checkpoints/distilled.pt $A/distilled_$n.pt; done
  echo "wrote $A/distilled_{5k,match,valid}.pt" ;;
pool_test)
  for n in distilled distilled_5k distilled_match distilled_valid; do
    echo "=== $n"
    $PY -m expanse.diagnose_geom --ckpt $A/$n.pt --steps 4 --n_student 4000 --n_teacher 200
  done ;;
archive)
  mkdir -p $G/old
  shopt -s nullglob
  for d in $G/geom_*; do mv "$d" $G/old/; done
  echo "moved earlier runs to $G/old" ;;
validate)
  { drift_arms 0; paradigm_arms 0; } | PAR=1 queue ;;
factorial)
  for s in 0 1 2; do
    echo "$G/geom_s$s $FLOW --seed $s $GM $SEL"
    echo "$G/geom_rec_s$s $FLOW --seed $s $GM --no_uncertainty --gamma_max 0"
    echo "$G/geom_end_s$s $FLOW --seed $s $GM"
    echo "$G/geom_probe_s$s $FLOW --seed $s $GM $SEL --gamma_max 0"
    echo "$G/geom_recmix_s$s $FLOW --seed $s $GM --no_uncertainty"
  done | PAR=1 queue ;;
paradigms)
  for s in 0 1 2; do paradigm_arms $s; done | PAR=1 queue ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac