#!/bin/bash
# Batch run script for GMRES (CPU)
# Usage: bash run.sh
# Set MATRIX_DIR below. Cores and NUMA binding are auto-detected; override if needed.

MATRIX_DIR="../../../matrix"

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
