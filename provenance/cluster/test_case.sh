#!/bin/bash
# Quick test of one case before its full run: ARTS and FAX on every 50th frequency for the first,
# middle and last column, 3 processes of 16 threads.
#
#   sbatch cluster/test_case.sh moist 51      # case, number of columns

#SBATCH --job-name=fax-test
#SBATCH --partition=compute
#SBATCH --account=um0878
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=00:30:00
#SBATCH --output=logs/test_%j.log

set -eo pipefail
CASE=${1:?usage: sbatch cluster/test_case.sh case n_columns}
N=${2:?usage: sbatch cluster/test_case.sh case n_columns}
source /sw/spack-levante/mambaforge-22.9.0-2-Linux-x86_64-kptncg/etc/profile.d/conda.sh
conda activate radlab
export ARTSFAX=$HOME/fax

for gas in fax arts; do
    for c in 0 $((N / 2)) $((N - 1)); do
        OMP_NUM_THREADS=16 /usr/bin/time -f "$gas $CASE c$c: %e s wall, %P CPU, %M kB" \
            python arts_rte_fluxes.py --gas-optics $gas --case $CASE --columns $c:$((c + 1)) \
            --stride 50 --out data/arts_rte/test 2>&1 | grep -v "INFO\|WARNING\|^LW\|^SW" &
    done
    wait
done
