#!/bin/bash
# Submit all HPC work of one part with one command (run from the repo folder):
#
#   hpc/submit.sh redo     <targets...>   new features: redo intl + crypto (all models)
#                                          and Lasso/Ridge (all assets)          CPU
#   hpc/submit.sh pooled   <target>       pooled Ridge and LightGBM, 3 horizons    CPU
#   hpc/submit.sh mlp      <target>       MLP, 3 horizons                          CPU
#   hpc/submit.sh lstm     <target>       LSTM, 3 horizons                         GPU (accelgor)
#   hpc/submit.sh ablation <target>       feature-group ablations (Ridge, LightGBM)
#                                          + long memory for crypto               CPU
#   hpc/submit.sh ablation_pooled <target>  the same bundles + past volatility (no_past)
#                                          for pooled Ridge/LightGBM and the MLP (h=1) CPU
#   hpc/submit.sh wide     <target>       Random Forest and LightGBM per asset on
#                                          their wider grids (run <target>_wide)  CPU
#   hpc/submit.sh harpool  <target>       pooled HAR: the pooled Ridge on the HAR inputs
#                                          only (run <target>_harpool)            CPU
#   hpc/submit.sh robust_pooled <target>  the four pooled models on a robustness target,
#                                          with the hyperparameters of garman_klass   CPU + GPU
#
# Every run is a chain of jobs of 12 h: the next one starts when the previous one
# ends and continues where it stopped (--resume); a job with nothing left to do
# ends in seconds. Every run writes its own files, so all chains can run at once.
# Robustness targets only cover 45 assets: CLASSES below is added automatically.
set -e
cd "$(dirname "$0")/.."
type module &>/dev/null || source /etc/profile >/dev/null 2>&1 || true
part=$1; shift
ROBUST="rogers_satchell yang_zhang close_to_close"
CLS_ROBUST="--classes:equity:bond:commodity:fx:crypto"

chain () {  # chain <name> <n jobs> <qsub resource options> -- <ARGS> [PRE]
    local name=$1 n=$2 res=$3 args=$4 pre=$5 prev="" id vars
    vars="ARGS=$args${pre:+,PRE=$pre}${VENV:+,VENV=$VENV}"
    for i in $(seq 1 $n); do
        id=$(qsub -N "$name" $res ${prev:+-W depend=afterany:$prev} -v "$vars" hpc/run_job.pbs)
        prev=$id
    done
    echo "$name: $n jobs, last $id"
}
classes () { [[ " $ROBUST " == *" $1 "* ]] && echo ":$CLS_ROBUST" || true; }
CPU="-l nodes=1:ppn=16 -l mem=32gb -l walltime=12:00:00"
GPU="-l nodes=1:ppn=quarter:gpus=1 -l mem=64gb -l walltime=12:00:00"

case $part in
  redo)
    module swap cluster/skiddo
    for t in "$@"; do
      # first job: forget intl + crypto (all models) and Lasso/Ridge (all assets);
      # then --resume recomputes exactly those
      chain "redo_$t" 2 "$CPU" "--target:$t$(classes $t)" \
            "--target:$t:--forget:--classes:intl:crypto+--target:$t:--forget:--models:lasso:ridge"
    done ;;
  pooled)
    module swap cluster/skiddo
    for m in ridge_pool lgbm_pool; do
      for h in 1 5 22; do
        chain "${m}_$1_$h" 2 "$CPU" "--target:$1:--models:$m:--horizons:$h$(classes $1)"
      done
    done ;;
  mlp)
    module swap cluster/skiddo
    for h in 1 5 22; do
      chain "mlp_$1_$h" 2 "$CPU" "--target:$1:--models:mlp:--horizons:$h$(classes $1)"
    done ;;
  lstm)
    module swap cluster/accelgor
    VENV=${VENV:-$VSC_SCRATCH/venv_accelgor}
    for h in 1 5 22; do
      chain "lstm_$1_$h" 3 "$GPU" "--target:$1:--models:lstm:--horizons:$h$(classes $1)"
    done ;;
  ablation)
    module swap cluster/skiddo
    # bundles of feature groups (src/features.py FEATURE_GROUPS) left out of Ridge and LightGBM
    declare -A BUNDLES=(
      [no_market]="vix:ivol:spillover"        # what other markets / options say
      [no_activity]="volume:orderflow"         # trading activity
      [no_measures]="estimators:rv"            # the other volatility measurements of today
      [no_asym]="asym"                         # leverage effect
      [no_longmem]="longmem"                   # memory beyond a month
      [no_session]="overnight:calendar"        # overnight gap, day of the week
    )
    for tag in "${!BUNDLES[@]}"; do
      chain "abl_${tag}_$1" 2 "$CPU" \
            "--target:$1:--models:ridge:lgbm:--drop:${BUNDLES[$tag]}:--tag:$tag$(classes $1)"
    done
    # long memory also for crypto (features_<target>_cryptolm.parquet, crypto only)
    chain "abl_cryptolm_$1" 1 "$CPU" \
          "--target:$1:--features:data/processed/features_$1_cryptolm.parquet:--classes:crypto:--models:lasso:ridge:rf:lgbm:--tag:cryptolm" ;;
  ablation_pooled)
    module swap cluster/skiddo
    # RQ4 for the best models: the same bundles, plus past volatility itself (no_past),
    # left out of the pooled Ridge and LightGBM (all horizons) and the MLP (h = 1).
    # Each bundle writes its own files (tag), so analyze --compare <target> <target>_<tag>
    # compares them model by model with the full run.
    declare -A BUNDLES=(
      [no_market]="vix:ivol:spillover" [no_activity]="volume:orderflow"
      [no_measures]="estimators:rv" [no_asym]="asym" [no_longmem]="longmem"
      [no_session]="overnight:calendar" [no_past]="har"
    )
    for tag in "${!BUNDLES[@]}"; do
      chain "ablp_${tag}_$1" 1 "$CPU" \
            "--target:$1:--models:ridge_pool:lgbm_pool:--drop:${BUNDLES[$tag]}:--tag:$tag$(classes $1)"
      chain "ablm_${tag}_$1" 2 "$CPU" \
            "--target:$1:--models:mlp:--horizons:1:--drop:${BUNDLES[$tag]}:--tag:$tag$(classes $1)"
    done
    # past volatility also for the per-asset Ridge and LightGBM (the other bundles exist)
    chain "abl_no_past_$1" 2 "$CPU" "--target:$1:--models:ridge:lgbm:--drop:har:--tag:no_past$(classes $1)" ;;
  wide)
    module swap cluster/skiddo
    # Random Forest and LightGBM per asset on their wider grids, one chain per asset
    # class (each its own file predictions_<target>_wide-<class>.parquet; analyze reads
    # them together as run <target>_wide)
    for c in equity stock intl bond commodity fx crypto; do
      n=3; [ $c = stock ] && n=4
      chain "wide_${c}_$1" $n "$CPU" "--target:$1:--models:rf:lgbm:--wide-grid:--classes:$c:--tag:wide-$c"
    done ;;
  harpool)
    module swap cluster/skiddo
    # pooled HAR = the pooled Ridge with every feature group left out except HAR's three
    # (the asset class stays as an input). Splits the gain of the pooled models into
    # pooling (HAR -> pooled HAR) and the extra inputs (pooled HAR -> ridge_pool).
    chain "harpool_$1" 1 "$CPU" \
          "--target:$1:--models:ridge_pool:--drop:asym:volume:overnight:orderflow:vix:ivol:calendar:longmem:estimators:rv:spillover:--tag:harpool$(classes $1)" ;;
  robust_pooled)
    # Do the pooled models also win on another target? Their hyperparameters are taken
    # over from garman_klass (copied tuning files: no new search, only early stopping and
    # the refit per year), so this costs a fraction of the main run and tests the same models.
    for m in ridge_pool lgbm_pool mlp lstm; do
      for h in 1 5 22; do
        src=results/pooled/tuning_garman_klass_${m}_h$h.json
        dst=results/pooled/tuning_$1_${m}_h$h.json
        [ -e "$dst" ] || cp "$src" "$dst"
      done
    done
    module swap cluster/skiddo
    for m in ridge_pool lgbm_pool mlp; do
      for h in 1 5 22; do
        chain "rp_${m}_$1_$h" 2 "$CPU" "--target:$1:--models:$m:--horizons:$h$(classes $1)"
      done
    done
    module swap cluster/accelgor
    VENV=${VENV:-$VSC_SCRATCH/venv_accelgor}
    for h in 1 5 22; do
      chain "rp_lstm_$1_$h" 2 "$GPU" "--target:$1:--models:lstm:--horizons:$h$(classes $1)"
    done ;;
  *)
    sed -n '2,26p' "$0"; exit 1 ;;
esac
squeue --me
