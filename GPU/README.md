# FastMPK-integrated GMRES (GPU)

Polynomial preconditioned GMRES solver using FastMPK for cache reuse, based on the Ginkgo library with CUDA backend.

## Variants
- **Ginkgo**: baseline GMRES with polynomial preconditioner using standard CSR SpMV
- **FastMPK**: same solver with polynomial evaluation replaced by FastMPK

## Dependencies
- CMake >= 3.16
- Ginkgo (https://github.com/ginkgo-project/ginkgo)
- CUDA Toolkit >= 11.7 (cuBLAS, cuSPARSE)
- OpenMP

## Build
```bash
cmake -B build -DGinkgo_DIR=<path/to/ginkgo/lib/cmake/Ginkgo> -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build
```
Set `CMAKE_CUDA_ARCHITECTURES` to 90 for H100 or 80 for A100. This produces `build/bench`.

## Run
Edit `run.sh` to set `MATRIX_DIR` to your matrix directory path, then:
```bash
bash run.sh
```

For a single matrix:
```bash
./build/bench <matrix.mtx>
```
Results (variant name, iterations, time) are printed to stdout.
