# FastMPK-integrated GMRES (CPU)

Polynomial preconditioned GMRES solver using FastMPK for cache reuse, based on the Ginkgo library.

## Variants
- **Ginkgo**: baseline GMRES with polynomial preconditioner using standard CSR SpMV
- **FastMPK**: same solver with polynomial evaluation replaced by FastMPK

## Dependencies
- CMake >= 3.16
- Ginkgo (https://github.com/ginkgo-project/ginkgo)
- Intel oneAPI 2025.1 or GCC >= 11.2
- OpenMP

## Build
```bash
cmake -B build -DGinkgo_DIR=<path/to/ginkgo/lib/cmake/Ginkgo>
cmake --build build
```
This produces `build/bench`.

## Run
Edit `run.sh` to set `MATRIX_DIR` and the `NUMA_CMD` for your platform, then:
```bash
bash run.sh
```
Adjust `OMP_NUM_THREADS` in the script to match your CPU core count.

For a single matrix:
```bash
OMP_NUM_THREADS=<N> OMP_PROC_BIND=close numactl --physcpubind=0-<N-1> --membind=0 ./build/bench <matrix.mtx>
```
Results (variant name, iterations, time) are printed to stdout.
