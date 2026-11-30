#!/usr/bin/env bash
# Short runs of every entry point. Runs go to experiments/smoke, logs to logs/smoke.
# QM9 runs only when the GPU has less than 2000 MiB in use.
#   bash jobs/smoke.sh
cd "$(dirname "$0")/.."
P="pixi run --frozen --no-install python"
C=$(( $(nproc) / 4 ))
S=experiments/smoke
rm -rf "$S" logs/smoke
mkdir -p logs/smoke

t () {
    local n=$1; shift
    local b=$(date +%s)
    if timeout 1200 "$@" > "logs/smoke/$n.log" 2>&1; then r=PASS; else r="FAIL($?)"; fi
    echo "$r $n $(( $(date +%s) - b ))s"
}

$P -c "import adm, expanse.core, expanse.run, expanse.core_qm9, expanse.run_qm9_flow, adm.explore, diffusiongym, dgl, torch; print('imports ok, torch', torch.__version__, torch.cuda.get_device_name(0))"

DR="--num_iters 3 --drift_steps 5 --batch_size 512 --n_pos 512 --n_neg_max 1024 --n_data 512 --seed_buffer --ft_min_dataset_size 0 --ema_decay 0.0 --thin_radius 0.05 --probe_h_max 1.0 --probe_beta 0 --probe_steps 130 --eval_samples 5000"
PRE="--num_iters 0 --pretrain_target_cov 0.033 --pretrain_tau 0.01 --pretrain_check_every 100 --pretrain_max_steps 300 --eval_samples 5000"
AF="$P -m adm.task_agnostic toy gp --num_iters 3 --no_visualize --seed 0 --strait_gap 2.0 --noise_scale 0.0 --ft_steps 20 --ft_min_dataset_size 0"
CPU="env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$C MKL_NUM_THREADS=$C EXPANSE_EXP=$PWD/$S EXPANSE_FIG=$PWD/logs/smoke/figs"
PD=$PWD/$S/drift/pre_drift_s0/checkpoints/pretrained.pt
PP=$PWD/$S/drift/pre_priming_s0/checkpoints/pretrained.pt

t pre_drift      $P -m expanse.run --dir $S/drift/pre_drift_s0 --seed 0 $PRE
t pre_priming    $P -m expanse.run --dir $S/drift/pre_priming_s0 --seed 0 $PRE --consolidation priming --noise_dim 2 --recon_steps 300
t drift_select   $P -m expanse.run --dir $S/drift/drift_gap2.0_s0 --seed 0 --gap 2.0 --resume_pretrained $PD $DR --probe_select
t drift_rec      $P -m expanse.run --dir $S/drift/drift_rec_gap2.0_s0 --seed 0 --gap 2.0 --resume_pretrained $PD $DR --samples_per_iter 0 --model_samples 64 --no_uncertainty --gamma_max 0
t priming_select $P -m expanse.run --dir $S/drift/priming_gap2.0_s0 --seed 0 --gap 2.0 --resume_pretrained $PP --consolidation priming --noise_dim 2 $DR --probe_select
t flow1_select   $AF --dir $S/strait/flow1_gap2.0_s0 --init_positives 512 --thin_radius 0.05 --probe_steps 130 --num_steps 1 --occupancy_probe --ot_coupling --probe_select
t actflow        $AF --dir $S/strait/af_w100_gap2.0_s0 --dps_weight 100
t vsd            $P -m expanse.baselines --dir $S/density/vsd_uni_gap2.0_s0 --seed 0 --gap 2.0 --method vsd --prior uniform --num_iters 3 --init_steps 50 --fit_steps 10 --cpe_steps 10 --eval_samples 5000
t genbo          $P -m expanse.baselines --dir $S/density/genbo_reg0.01_uni_gap2.0_s0 --seed 0 --gap 2.0 --method genbo --prior uniform --reg 0.01 --refit --refit_steps 20 --num_iters 3 --init_steps 50 --eval_samples 5000
t capture        env EXPANSE_LOGS=$PWD/logs/smoke/capture $P -m expanse.capture $S/drift/drift_gap2.0_s0 --ckpts last.pt --n 2000
t coverage       $CPU $P -m expanse.evaluate coverage --n 20000 --tau 0.05 $S/drift/drift_gap2.0_s0 $S/drift/priming_gap2.0_s0 $S/strait/flow1_gap2.0_s0 $S/strait/af_w100_gap2.0_s0 $S/density/vsd_uni_gap2.0_s0
t numbers        $CPU $P -m expanse.dump_numbers results
t figures        $CPU $P -m expanse.figures_toy results

if [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ]; then
    L=$(DRY=1 bash jobs/qm9.sh factorial 2>/dev/null | grep -m1 "qm9_s0 :: ")
    Q=${L#* :: }
    Q=${Q% --dir *}
    t qm9 $Q --num_iters 2 --dir $PWD/$S/qm9/qm9_s0
else
    echo "qm9 skipped, GPU in use"
fi

echo "errors in: $(grep -l 'Traceback\|FAILED' logs/smoke/*.log 2>/dev/null | tr '\n' ' ')"