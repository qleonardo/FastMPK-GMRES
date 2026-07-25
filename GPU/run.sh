#!/bin/bash
# Batch run script for GMRES (GPU)
# Usage: bash run.sh
# Set MATRIX_DIR below to the path of your matrix directory

MATRIX_DIR="${MATRIX_DIR:-../matrix}"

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
    ./build/bench $MATRIX_DIR/$m/$m.mtx
done
