#!/bin/bash
#SBATCH --job-name=gmres
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 24
#SBATCH -p v6_384
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
# Quick-verification script for FastMPK-GMRES CPU: configures threads/NUMA
# automatically and runs the solver over the test matrices.
# Usage: bash run.sh
# Optional env overrides (no script editing needed):
#   MATRIX_DIR=<path>    OMP_NUM_THREADS=<n>    NUMA_CMD="<numactl ...>" | "none"
echo "=== RUNNING ON NODE: $(hostname) ==="
echo "=== JOBID: $SLURM_JOB_ID ==="

MATRIX_DIR="${MATRIX_DIR:-../matrix}"

# Auto-detect thread count; fall back to all visible cores
if [ -z "$OMP_NUM_THREADS" ]; then
    NUMA_BIND=$(lscpu 2>/dev/null | awk '/^NUMA node0 CPU/ {print $NF}')
    if [ -n "$NUMA_BIND" ]; then
        OMP_NUM_THREADS=$(echo $NUMA_BIND | awk -F- '{print $2-$1+1}')
    else
        OMP_NUM_THREADS=$(nproc 2>/dev/null || echo 1)
    fi
fi
export OMP_NUM_THREADS

# NUMA binding: honor NUMA_CMD override; auto-detect otherwise; skip if detection fails
if [ -z "$NUMA_CMD" ]; then
    NUMA_BIND=$(lscpu 2>/dev/null | awk '/^NUMA node0 CPU/ {print $NF}')
    if [ -n "$NUMA_BIND" ]; then
        NUMA_CMD="numactl --physcpubind=$NUMA_BIND --membind=0"
    else
        echo "WARNING: NUMA topology not detected; running without binding"
        NUMA_CMD=""
    fi
fi
[ "$NUMA_CMD" = "none" ] && NUMA_CMD=""

matrices=(
    "af_shell10"
    "audikw_1"
    "Geo_1438"
    "gsm_106857"
    "Serena"
    "Long_Coup_dt0"
    "SiO2"
)

for m in ${matrices[@]}
do
    echo "=== $m ==="
    OMP_PROC_BIND=close $NUMA_CMD ./build/bench $MATRIX_DIR/$m/$m.mtx
done
