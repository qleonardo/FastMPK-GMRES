# FastMPK-GMRES

Polynomial preconditioned GMRES solver accelerated by FastMPK, based on the [Ginkgo](https://github.com/ginkgo-project/ginkgo) linear algebra library.

Replaces the standard CSR-based SpMV in the polynomial preconditioner with FastMPK to exploit cache reuse across successive SpMVs, achieving up to 1.68× end-to-end speedup on CPU and 1.40× on GPU.

## Structure

```
FastMPK-GMRES/
├── CPU/    ← Ginkgo OmpExecutor backend
└── GPU/    ← Ginkgo CudaExecutor backend (CUDA + cuBLAS + cuSPARSE)
```

## Dependencies

- CMake ≥ 3.16
- [Ginkgo](https://github.com/ginkgo-project/ginkgo)
- OpenMP
- GPU: CUDA Toolkit ≥ 11.7

## Build

```bash
cmake -B build -DGinkgo_DIR=<path/to/ginkgo/lib/cmake/Ginkgo>
cmake --build build
```

For GPU, add `-DCMAKE_CUDA_ARCHITECTURES=90` (H100) or `=80` (A100).

## Run

Edit `run.sh` to set the matrix directory path, then:
```bash
bash run.sh
```

For a single matrix:
```bash
./build/bench <matrix.mtx>
```

## Reference

If you use this code, please cite:

> Haozhong Qiu et al., "FastMPK: Unleashing Cache Reuse for Sparse Matrix Power Kernels on Many-Core Architectures," *SC26: The International Conference for High Performance Computing, Networking, Storage, and Analysis*, 2026. (to appear)
