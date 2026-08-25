#!/bin/bash
#SBATCH --job-name=gmres_gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
# Quick-verification script for FastMPK-GMRES GPU.
# Usage: bash run.sh
# Optional env override (no script editing needed):
#   MATRIX_DIR=<path>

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
