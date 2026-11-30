#!/bin/bash
# Quick test before the full runs, on every 50th frequency: ARTS and FAX for RFMIP and RCE, and how
# best to fill a 128-core node (one process with all threads, or several processes sharing them).
#
#   sbatch cluster/test_job.sh        then look at logs/test_<jobid>.log and data/arts_rte/test/

#SBATCH --job-name=fax-test
#SBATCH --partition=compute
#SBATCH --account=um0878
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=01:00:00
#SBATCH --output=logs/test_%j.log

set -eo pipefail
source /sw/spack-levante/mambaforge-22.9.0-2-Linux-x86_64-kptncg/etc/profile.d/conda.sh
conda activate radlab
export ARTSFAX=$HOME/fax
OUT=data/arts_rte/test
STRIDE=50

run() {  # threads, label, arguments...
    local threads=$1 label=$2
    shift 2
    OMP_NUM_THREADS=$threads /usr/bin/time -f "$label: %e s wall, %P CPU, %M kB" \
        python arts_rte_fluxes.py --stride $STRIDE --out $OUT "$@" 2>&1 | grep -v "INFO\|WARNING"
}

# both models, both cases
for gas in fax arts; do
    run 128 "$gas rfmip v0 c0:8, 1 x 128 threads" --gas-optics $gas --case rfmip --variant 0 --columns 0:8
    run 128 "$gas rce c0:4, 1 x 128 threads" --gas-optics $gas --case rce --columns 0:4
done

# the same ARTS work as 8 processes of 16 threads, one column each, and 4 of 32 with two each
start=$(date +%s)
for c in $(seq 0 7); do
    run 16 "arts rfmip v0 c$c, 8 x 16 threads" --gas-optics arts --case rfmip --variant 0 --columns $c:$((c + 1)) &
done
wait
echo "8 x 16 threads: $(( $(date +%s) - start )) s wall in all"

start=$(date +%s)
for c in 0 2 4 6; do
    run 32 "arts rfmip v0 c$c:$((c + 2)), 4 x 32 threads" --gas-optics arts --case rfmip --variant 0 --columns $c:$((c + 2)) &
done
wait
echo "4 x 32 threads: $(( $(date +%s) - start )) s wall in all"
