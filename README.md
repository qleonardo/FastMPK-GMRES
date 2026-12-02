# FastMPK-GMRES

Polynomial preconditioned GMRES solver accelerated by FastMPK, based on the [Ginkgo](https://github.com/ginkgo-project/ginkgo) linear algebra library.

This repository is the official code of our SC26 paper *FastMPK: Unleashing Cache Reuse for Sparse Matrix Power Kernels on Many-Core Architectures* ([IEEE CSDL](https://www.computer.org/csdl/proceedings-article/sc/2026/478900a927/2lkuA1UWGEo)).

Replaces the standard CSR-based SpMV in the polynomial preconditioner with FastMPK to exploit cache reuse across successive SpMVs, achieving up to 1.68× end-to-end speedup on CPU and 1.40× on GPU.

## Quick Start

```bash
# Download test matrices (requires Python 3)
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

- Python 3 (for `download_matrices.py`)
- CMake ≥ 3.16
- [Ginkgo](https://github.com/ginkgo-project/ginkgo) (v1.11.0, built with CUDA support for the GPU part)
- OpenMP
- GPU: CUDA Toolkit ≥ 11.7 (Ginkgo currently supports up to CUDA 12.x)

## Run

`run.sh` performs a quick verification: it auto-configures the thread count and NUMA binding on CPU (skipping binding with a warning if the topology cannot be detected) and runs both solver variants over the test matrices. After each matrix, the program prints iteration counts and times, followed by the end-to-end speedup:

```
=== Results ===
Method         Iter      Time(s)
Ginkgo         54        31.21
FastMPK        54        14.20

FastMPK end-to-end speedup over Ginkgo: 2.20x
```

Both variants must report identical iteration counts (identical arithmetic). All machine-specific settings are configurable via environment variables — no script editing needed:

```bash
bash run.sh                                  # defaults everywhere
MATRIX_DIR=/path/to/mat bash run.sh          # custom matrix directory
OMP_NUM_THREADS=32 bash run.sh               # custom thread count
NUMA_CMD="none" bash run.sh                  # disable NUMA binding
```

Single matrix:
```bash
./build/bench <matrix.mtx>
```

## Reference

If you use FastMPK-GMRES in your research, please cite:

> Haozhong Qiu, Chuanfu Xu, Jianbin Fang, Shengguo Li, Chunye Gong, Tiaojie Xiao, Xiang Gao, Liang Deng, Jian Zhang, Zhe Dai, Yue Ding, Yue Wang, Zhimeng Han, Qingsong Wang, Wenjing Zhang, Yonggang Che, Jie Liu. "FastMPK: Unleashing Cache Reuse for Sparse Matrix Power Kernels on Many-Core Architectures." In *Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC26)*, pp. 938-953, IEEE Computer Society, 2026, doi: 10.1109/SC51908.2026.00062.

```bibtex
@inproceedings{qiu2026fastmpk,
  author    = {Qiu, Haozhong and Xu, Chuanfu and Fang, Jianbin and Li, Shengguo and Gong, Chunye and Xiao, Tiaojie and Gao, Xiang and Deng, Liang and Zhang, Jian and Dai, Zhe and Ding, Yue and Wang, Yue and Han, Zhimeng and Wang, Qingsong and Zhang, Wenjing and Che, Yonggang and Liu, Jie},
  title     = {FastMPK: Unleashing Cache Reuse for Sparse Matrix Power Kernels on Many-Core Architectures},
  booktitle = {Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC26)},
  pages     = {938--953},
  doi       = {10.1109/SC51908.2026.00062},
  publisher = {IEEE Computer Society},
  year      = {2026}
}
```
