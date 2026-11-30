#!/bin/bash
# High-resolution ARTS or FAX fluxes with RTE, as a SLURM array: one node per (variant, 8 columns),
# 8 processes of 16 threads each, one column per process (the quickest split in cluster/test_job.sh).
#
#   sbatch --array=0-38 cluster/arts_rte_array.sh arts rfmip   # 3 variants x 13 blocks of 8 columns
#   sbatch --array=0-7  cluster/arts_rte_array.sh arts rce     # 2 variants x 4 blocks of 8 columns
#   sbatch --array=0-13 cluster/arts_rte_array.sh arts moist   # 2 variants x 7 blocks of 8 columns
#   (the same with fax, which takes minutes rather than hours)
#
# Then join the columns:  python cluster/join_arts_rte.py arts rfmip
# Run from the fax_basics folder. ARTSFAX points at the artsfax checkout (default ~/fax).

#SBATCH --job-name=arts-rte
#SBATCH --partition=compute
#SBATCH --account=um0878
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.log

set -eo pipefail

GAS=${1:?usage: sbatch --array=... arts_rte_array.sh arts|fax rfmip|rce|moist}
CASE=${2:?usage: sbatch --array=... arts_rte_array.sh arts|fax rfmip|rce|moist}
CONDA_SH=${CONDA_SH:-/sw/spack-levante/mambaforge-22.9.0-2-Linux-x86_64-kptncg/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-radlab}
export ARTSFAX=${ARTSFAX:-$HOME/fax}
WORKERS=8
THREADS=$(( SLURM_CPUS_PER_TASK / WORKERS ))

case $CASE in
    rfmip) VARIANTS=(0 1 2); N_COLUMNS=100 ;;
    rce)   VARIANTS=(0 1);   N_COLUMNS=32 ;;
    moist) VARIANTS=(0 1);   N_COLUMNS=51 ;;
    *) echo "unknown case $CASE"; exit 1 ;;
esac
N_BLOCKS=$(( (N_COLUMNS + WORKERS - 1) / WORKERS ))
VARIANT=${VARIANTS[$(( SLURM_ARRAY_TASK_ID / N_BLOCKS ))]}
FIRST=$(( (SLURM_ARRAY_TASK_ID % N_BLOCKS) * WORKERS ))

source "$CONDA_SH"
conda activate "$CONDA_ENV"
mkdir -p logs data/arts_rte
echo "$GAS $CASE variant $VARIANT, columns from $FIRST, $WORKERS x $THREADS threads on $(hostname)"

for (( c = FIRST; c < FIRST + WORKERS && c < N_COLUMNS; c++ )); do
    out=data/arts_rte/fluxes_${GAS}-highres_${CASE}_v$(printf %03d "$VARIANT")_c${c}-$((c + 1)).nc
    if [[ -f $out ]]; then
        echo "$out exists, skipping"
        continue
    fi
    OMP_NUM_THREADS=$THREADS python arts_rte_fluxes.py --gas-optics "$GAS" --case "$CASE" \
        --variant "$VARIANT" --columns "$c:$((c + 1))" --frequency-chunk 5000 \
        > "logs/${GAS}_${CASE}_v${VARIANT}_c${c}.log" 2>&1 &
done
wait
ls data/arts_rte/fluxes_${GAS}-highres_${CASE}_v$(printf %03d "$VARIANT")_c*.nc | wc -l
echo "done"
