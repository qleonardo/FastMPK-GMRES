# FastMPK-GMRES

Polynomial preconditioned GMRES solver accelerated by FastMPK, based on the [Ginkgo](https://github.com/ginkgo-project/ginkgo) linear algebra library.

Replaces the standard CSR-based SpMV in the polynomial preconditioner with FastMPK to exploit cache reuse across successive SpMVs, achieving up to 1.68× end-to-end speedup on CPU and 1.40× on GPU.

## Quick Start

```bash
# Download test matrices
python download_matrices.py --dir matrix

# Build & run (CPU)
cd CPU
cmake -B build -DGinkgo_DIR=<path/to/ginkgo/lib/cmake/Ginkgo>
cmake --build build
bash run.sh

# Build & run (GPU)
cd GPU
cmake -B build -DGinkgo_DIR=<path/to/ginkgo/lib/cmake/Ginkgo> -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build
bash run.sh
```

## Structure

```
FastMPK-GMRES/
├── download_matrices.py   ← download 7 representative SuiteSparse matrices
├── CPU/                   ← Ginkgo OmpExecutor
└── GPU/                   ← Ginkgo CudaExecutor (CUDA)
```

## Dependencies

- CMake ≥ 3.16
- [Ginkgo](https://github.com/ginkgo-project/ginkgo)
- OpenMP
- GPU: CUDA Toolkit ≥ 11.7

## Reference

> Haozhong Qiu et al., "FastMPK: Unleashing Cache Reuse for Sparse Matrix Power Kernels on Many-Core Architectures," *SC26*, 2026. (to appear)
