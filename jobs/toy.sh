#!/usr/bin/env bash
# Two-dimensional benchmark, one stage per figure. Run pretrain first. GPU stages run one at a time.
# Runs are <paradigm>_<arm>_gap<g>_s<seed>, paradigm in drift, priming, flow1, flow10, flow100.
# The paradigm's own method has no arm token. rec is Rec-F: own samples, no probe, no mixture.
# Probe travel is K x delta = 130 x 0.05 = 6.5 at every gap. No setting depends on the gap.
#   bash jobs/toy.sh pretrain     drifting and Priming generators, seeds 0-4
#   bash jobs/toy.sh actflow      released ActFlow at 100 steps, w=100 and w=13, and its recursive baseline  (PAR=1)
#   bash jobs/toy.sh expanse      drifting, gaps 0 to 6
#   bash jobs/toy.sh factorial    drifting Rec-F and Rec-F + mixture at every gap, probe without mixture at gaps 1 2 4 6
#   bash jobs/toy.sh priming      Priming, its probe without mixture and its Rec-F at gaps 0 1 2 4 6, Rec-F + mixture at gaps 1 2
#   bash jobs/toy.sh flow         flow and its Rec-F at 1, 10 and 100 steps, gaps 0 1 2 4 6, independent coupling at gap 2
#   bash jobs/toy.sh marginal     drifting without the pull marginal, with and without the mixture, gaps 2 4 6
#   bash jobs/toy.sh ablations    every part of the method knocked out once at gap 2, drifting, then one-step flow, then Priming
#   bash jobs/toy.sh sweeps       travel and seed scale at gap 2
#   bash jobs/toy.sh controls     random and kNN probe directions for drifting, gaps 0 1 2
#   bash jobs/toy.sh density      VSD and GenBO priors, box sweep with drifting
#   bash jobs/toy.sh regularizer  GenBO with its released regularizer (CPU)
#   bash jobs/toy.sh baselines    every run that does not depend on the probe: Rec-F arms, VSD and GenBO priors and boxes
#   bash jobs/toy.sh ray          method test: random rays with query selection, no rejections, no pull marginal, drifting gaps 2 6
#   bash jobs/toy.sh end          endpoint arm of the selection pilot: drifting gaps 0 2 6, Priming gaps 1 2, one-step flow gaps 2 4
#   bash jobs/toy.sh final        drifting ablations at gap 6, the method at every gap, one-step flow and Priming at the remaining gaps
#   bash jobs/toy.sh ablations6   the ablations at gap 6 for Priming and one-step flow, matching drifting
#   bash jobs/toy.sh capture      capture analysis and first-hit runs at gap 2, after expanse and sweeps
# Never overwrite this file while a stage is running: bash reads it as it executes.
set -euo pipefail
source "$(dirname "$0")/common.sh"
STAGE=${1:?stage}
D=$EXP/drift; S=$EXP/strait; N=$EXP/density
DRIFT="$PY -m expanse.run"
AF="$PY -m adm.task_agnostic toy gp --num_iters 500 --no_visualize"
BASE="$PY -m expanse.baselines"
CPU="env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"
PRETRAIN="--num_iters 0 --pretrain_target_cov 0.033 --pretrain_tau 0.01 --pretrain_check_every 100 --pretrain_max_steps 5000"
LOOP_END="--num_iters 500 --drift_steps 100 --batch_size 512 --n_pos 512 --n_neg_max 1024 --n_data 512 --seed_buffer --ft_min_dataset_size 0 --ema_decay 0.0 --thin_radius 0.05 --probe_h_max 1.0 --probe_beta 0 --probe_steps 130"
LOOP="$LOOP_END --probe_select"
PRIMING="--consolidation priming --noise_dim 2"
OWN="--samples_per_iter 0 --model_samples 64 --no_uncertainty"
W100="--noise_scale 0.0 --dps_weight 100"
W13="--noise_scale 0.0 --dps_weight 13"
FLOW_END="--noise_scale 0.0 --init_positives 512 --thin_radius 0.05 --ft_min_dataset_size 0 --probe_steps 130"
FLOW="$FLOW_END --probe_select"
PROBE="--occupancy_probe"
OT="--ot_coupling"
RAY="--probe_mode random_direction"
SUB="0.0 1.0 2.0 4.0 6.0"
ABL=("seedonly --probe_steps 0" "noanneal --probe_h_max 0.1 --probe_seed_h 1.0"
     "nothin --thin_radius 0.0" "random --probe_mode random_direction"
     "knn --probe_mode knn_novelty --knn 15")
GAPS="0.0 0.5 1.0 1.5 2.0 2.5 3.0 4.0 5.0 6.0"
seeds () { case $1 in 3.0|5.0) echo "0 1 2";; *) echo "0 1 2 3 4";; esac; }
ex () { echo "$1 $DRIFT --seed $2 --gap $3 --resume_pretrained $ROOT/$D/pre_drift_s$2/checkpoints/pretrained.pt ${*:4}"; }
pp () { echo "$1 $DRIFT --seed $2 --gap $3 --resume_pretrained $ROOT/$D/pre_priming_s$2/checkpoints/pretrained.pt $PRIMING ${*:4}"; }
af () { echo "$1 $AF --seed $2 --strait_gap $3 ${*:4}"; }
fl () { echo "$1 $AF --seed $2 --strait_gap $3 $FLOW --num_steps $4 ${*:5}"; }
prior () { case $1 in pre) echo "--prior gaussian --prior_std 0.1";; uni) echo "--prior uniform";;
                        g*) echo "--prior gaussian --prior_std ${1#g}";; esac; }

case $STAGE in
pretrain)
  for s in 0 1 2 3 4; do
    echo "$D/pre_drift_s$s $DRIFT --seed $s $PRETRAIN"
    echo "$D/pre_priming_s$s $DRIFT --seed $s $PRETRAIN $PRIMING"
  done | queue ;;
actflow)
  for g in $GAPS; do for s in $(seeds $g); do
    af $S/af_w100_gap${g}_s$s $s $g $W100
    af $S/af_w13_gap${g}_s$s $s $g $W13
    af $S/af_rec_gap${g}_s$s $s $g $W100 --no_uncertainty
  done; done | queue ;;
expanse)
  for g in $GAPS; do for s in $(seeds $g); do
    ex $D/drift_gap${g}_s$s $s $g $LOOP
  done; done | queue ;;
factorial)
  { for g in $GAPS; do for s in $(seeds $g); do
      ex $D/drift_rec_gap${g}_s$s $s $g $LOOP $OWN --gamma_max 0
      ex $D/drift_recmix_gap${g}_s$s $s $g $LOOP $OWN
    done; done
    for g in 1.0 2.0 4.0 6.0; do for s in $(seeds $g); do
      ex $D/drift_probe_gap${g}_s$s $s $g $LOOP --gamma_max 0
    done; done; } | queue ;;
priming)
  { for g in $SUB; do for s in 0 1 2 3 4; do
      pp $D/priming_gap${g}_s$s $s $g $LOOP
      pp $D/priming_probe_gap${g}_s$s $s $g $LOOP --gamma_max 0
      pp $D/priming_rec_gap${g}_s$s $s $g $LOOP $OWN --gamma_max 0
    done; done
    for g in 1.0 2.0; do for s in 0 1 2 3 4; do
      pp $D/priming_recmix_gap${g}_s$s $s $g $LOOP $OWN
    done; done; } | queue ;;
flow)
  { for n in 1 10 100; do
      for g in $SUB; do for s in 0 1 2; do
        fl $S/flow${n}_gap${g}_s$s $s $g $n $PROBE $OT
        fl $S/flow${n}_rec_gap${g}_s$s $s $g $n $OT --no_uncertainty
      done; done
      for s in 0 1 2; do fl $S/flow${n}_ind_gap2.0_s$s $s 2.0 $n $PROBE; done
    done; } | queue ;;
marginal)
  for g in 2.0 4.0 6.0; do for s in 0 1 2 3 4; do
    ex $D/drift_nomarg_gap${g}_s$s $s $g $LOOP --no_marginal
    ex $D/drift_nomarg_probe_gap${g}_s$s $s $g $LOOP --no_marginal --gamma_max 0
  done; done | queue ;;
ablations)
  { for x in "${ABL[@]}" "probe --gamma_max 0" "nomarg --no_marginal"; do
      read -r arm flags <<< "$x"
      for s in 0 1 2 3 4; do ex $D/drift_${arm}_gap2.0_s$s $s 2.0 $LOOP $flags; done
    done
    for x in "${ABL[@]}"; do
      read -r arm flags <<< "$x"
      for s in 0 1 2; do fl $S/flow1_${arm}_gap2.0_s$s $s 2.0 1 $PROBE $OT $flags; done
    done
    for x in "${ABL[@]}" "probe --gamma_max 0"; do
      read -r arm flags <<< "$x"
      for s in 0 1 2 3 4; do pp $D/priming_${arm}_gap2.0_s$s $s 2.0 $LOOP $flags; done
    done; } | queue ;;
sweeps)
  for s in 0 1 2; do
    for st in 10 20 30 34 38 40 44 45 46 47 48 50; do
      ex $D/drift_tr${st}_sh0_gap2.0_s$s $s 2.0 $LOOP --probe_seed_h 0.0 --probe_steps $st
    done
    for sh in 0.2 0.4 0.6 0.8 1.0 1.1 1.2 1.3 1.4; do
      ex $D/drift_sh${sh}_tr0_gap2.0_s$s $s 2.0 $LOOP --probe_seed_h $sh --probe_steps 0
    done
  done | queue ;;
controls)
  for g in 0.0 1.0 2.0; do for s in 0 1 2 3 4; do
    ex $D/drift_random_gap${g}_s$s $s $g $LOOP --probe_mode random_direction
    ex $D/drift_knn_gap${g}_s$s $s $g $LOOP --probe_mode knn_novelty --knn 15
  done; done | queue ;;
density)
  { for g in 0.0 1.0 2.0; do for s in 0 1 2; do for m in vsd genbo; do for p in pre g0.5 g1.0 g2.0 uni; do
      echo "$N/${m}_${p}_gap${g}_s$s $BASE --seed $s --gap $g --method $m $(prior $p)"
    done; done; done; done
    for b in 5.5 11.0 22.0 44.0; do for s in 0 1 2; do
      ex $D/drift_box${b}_gap2.0_s$s $s 2.0 $LOOP --box $b
      for m in vsd genbo; do
        echo "$N/${m}_uni_box${b}_gap2.0_s$s $BASE --seed $s --gap 2.0 --box $b --method $m --prior uniform"
      done
    done; done; } | queue ;;
regularizer)
  { for r in 0.0 0.01 0.1; do for g in 0.0 1.0 2.0; do for s in 0 1 2; do
      echo "$N/genbo_refit_reg${r}_gap${g}_s$s $CPU $BASE --seed $s --gap $g --method genbo $(prior pre) --reg $r --refit --refit_steps 5000"
    done; done; done
    for p in g0.5 g1.0 g2.0 uni; do for g in 0.0 1.0 2.0; do for s in 0 1 2; do
      echo "$N/genbo_reg0.01_${p}_gap${g}_s$s $CPU $BASE --seed $s --gap $g --method genbo $(prior $p) --reg 0.01 --refit --refit_steps 5000"
    done; done; done; } | queue ;;
baselines)
  { for g in $GAPS; do for s in $(seeds $g); do
      ex $D/drift_rec_gap${g}_s$s $s $g $LOOP $OWN --gamma_max 0
      ex $D/drift_recmix_gap${g}_s$s $s $g $LOOP $OWN
    done; done
    for g in $SUB; do for s in 0 1 2 3 4; do
      pp $D/priming_rec_gap${g}_s$s $s $g $LOOP $OWN --gamma_max 0
    done; done
    for g in 1.0 2.0; do for s in 0 1 2 3 4; do
      pp $D/priming_recmix_gap${g}_s$s $s $g $LOOP $OWN
    done; done
    for n in 1 10 100; do for g in $SUB; do for s in 0 1 2; do
      fl $S/flow${n}_rec_gap${g}_s$s $s $g $n $OT --no_uncertainty
    done; done; done
    for g in 0.0 1.0 2.0; do for s in 0 1 2; do for m in vsd genbo; do for p in pre g0.5 g1.0 g2.0 uni; do
      echo "$N/${m}_${p}_gap${g}_s$s $BASE --seed $s --gap $g --method $m $(prior $p)"
    done; done; done; done
    for b in 5.5 11.0 22.0 44.0; do for s in 0 1 2; do for m in vsd genbo; do
      echo "$N/${m}_uni_box${b}_gap2.0_s$s $BASE --seed $s --gap 2.0 --box $b --method $m --prior uniform"
    done; done; done; } | queue ;;
end)
  { for g in 0.0 2.0 6.0; do for s in 0 1 2 3 4; do
      ex $D/drift_end_gap${g}_s$s $s $g $LOOP_END
    done; done
    for g in 1.0 2.0; do for s in 0 1 2 3 4; do
      pp $D/priming_end_gap${g}_s$s $s $g $LOOP_END
    done; done
    for g in 2.0 4.0; do for s in 0 1 2; do
      echo "$S/flow1_end_gap${g}_s$s $AF --seed $s --strait_gap $g $FLOW_END --num_steps 1 $PROBE $OT"
    done; done; } | queue ;;
capture)
  $PY -m expanse.capture $D/drift_gap2.0_s{0,1,2,3,4} --launch $D/drift_gap2.0_s0
  $PY -m expanse.capture $D/drift_tr*_sh0_gap2.0_s* $D/drift_sh*_tr0_gap2.0_s* ;;
ray)
  for g in 2.0 6.0; do for s in 0 1 2 3 4; do
    ex $D/drift_ray_gap${g}_s$s $s $g $LOOP $RAY --gamma_max 0 --no_marginal
  done; done | queue ;;
final)
  { for x in "${ABL[@]}" "probe --gamma_max 0" "nomarg --no_marginal"; do
      read -r arm flags <<< "$x"
      for s in 0 1 2 3 4; do ex $D/drift_${arm}_gap6.0_s$s $s 6.0 $LOOP $flags; done
    done
    for g in $GAPS; do for s in $(seeds $g); do ex $D/drift_gap${g}_s$s $s $g $LOOP; done; done
    for g in 0.0 1.0 6.0; do for s in 0 1 2; do fl $S/flow1_gap${g}_s$s $s $g 1 $PROBE $OT; done; done
    for g in 0.0 4.0 6.0; do for s in 0 1 2 3 4; do pp $D/priming_gap${g}_s$s $s $g $LOOP; done; done; } | queue ;;
ablations6)
  { for x in "${ABL[@]}"; do
      read -r arm flags <<< "$x"
      for s in 0 1 2; do fl $S/flow1_${arm}_gap6.0_s$s $s 6.0 1 $PROBE $OT $flags; done
    done
    for s in 0 1 2; do
      echo "$S/flow1_end_gap6.0_s$s $AF --seed $s --strait_gap 6.0 $FLOW_END --num_steps 1 $PROBE $OT"
    done
    for x in "${ABL[@]}" "probe --gamma_max 0"; do
      read -r arm flags <<< "$x"
      for s in 0 1 2 3 4; do pp $D/priming_${arm}_gap6.0_s$s $s 6.0 $LOOP $flags; done
    done
    for s in 0 1 2 3 4; do
      pp $D/priming_end_gap6.0_s$s $s 6.0 $LOOP_END
      pp $D/priming_recmix_gap6.0_s$s $s 6.0 $LOOP $OWN
    done; } | queue ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac
