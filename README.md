# High-Throughput GPU Image Processing Pipeline (CUDA C++)

## Overview
This project implements a multi-stage computer vision pipeline (**RGB-to-Grayscale $\rightarrow$ 3x3 Gaussian Blur $\rightarrow$ Sobel Edge Detection**) in CUDA C++ and benchmarks three execution strategies across varying image resolutions (from $512\times512$ up to $4096\times4096$):
1. **CPU Baseline:** Single-threaded C++ reference implementation.
2. **Naive GPU Implementation:** 2D grid/block CUDA kernels reading directly from global device memory.
3. **Shared-Memory Tiled GPU Implementation:** Uses `18x18` `__shared__` memory tiles (`16x16` active threads + `1px` halo apron) to eliminate redundant global VRAM reads during 2D convolutions.

## Hardware & Environment
- **Environment:** Google Colab GPU Runtime
- **GPU:** NVIDIA Tesla T4 (2,560 CUDA Cores, 16 GB GDDR6, Compute Capability `sm_75`)
- **Compiler:** `nvcc` with `-O3 -std=c++17 -arch=sm_75`
- **Dependencies:** Zero external binary dependencies (`stb_image.h` and `stb_image_write.h` included in `/include`).

## Build & Run
```bash
make
./image_pipeline
