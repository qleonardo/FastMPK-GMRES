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
# Batch run script for GMRES (CPU)
# Usage: sbatch run.sh    (or: bash run.sh)
# Set MATRIX_DIR below.
echo "=== RUNNING ON NODE: $(hostname) ==="
echo "=== JOBID: $SLURM_JOB_ID ==="

MATRIX_DIR="${MATRIX_DIR:-../matrix}"

# Auto-detect: use all physical cores of NUMA node 0
NUMA_BIND=$(lscpu | awk '/^NUMA node0 CPU/ {print $NF}')
OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(echo $NUMA_BIND | awk -F- '{print $2-$1+1}')}
NUMA_CMD="numactl --physcpubind=$NUMA_BIND --membind=0"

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
    OMP_NUM_THREADS=$OMP_NUM_THREADS OMP_PROC_BIND=close $NUMA_CMD ./build/bench $MATRIX_DIR/$m/$m.mtx
done
