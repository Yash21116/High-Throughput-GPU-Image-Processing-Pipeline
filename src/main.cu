#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <filesystem>
#include <cuda_runtime.h>

#define STB_IMAGE_IMPLEMENTATION
#include "../include/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../include/stb_image_write.h"

namespace fs = std::filesystem;

#define TILE_W 16
#define HALO 1
#define SHARED_W (TILE_W + 2 * HALO)

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error at " << __FILE__ << ":" << __LINE__ << " - " \
                      << cudaGetErrorString(err) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// ==========================================
// 1. CPU BASELINE
// ==========================================
void processImageCPU(const unsigned char* rgb, unsigned char* out, int width, int height, int channels) {
    std::vector<unsigned char> gray(width * height, 0);
    std::vector<unsigned char> blur(width * height, 0);

    for (int i = 0; i < width * height; ++i) {
        if (channels >= 3) {
            int idx = i * channels;
            gray[i] = static_cast<unsigned char>(0.299f * rgb[idx] + 0.587f * rgb[idx + 1] + 0.114f * rgb[idx + 2]);
        } else {
            gray[i] = rgb[i * channels];
        }
    }

    const float gauss[3][3] = {{1/16.f, 2/16.f, 1/16.f}, {2/16.f, 4/16.f, 2/16.f}, {1/16.f, 2/16.f, 1/16.f}};
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float sum = 0.0f;
            for (int ky = -1; ky <= 1; ++ky) {
                for (int kx = -1; kx <= 1; ++kx) {
                    int py = std::min(std::max(y + ky, 0), height - 1);
                    int px = std::min(std::max(x + kx, 0), width - 1);
                    sum += gray[py * width + px] * gauss[ky + 1][kx + 1];
                }
            }
            blur[y * width + x] = static_cast<unsigned char>(sum);
        }
    }

    const int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    const int Gy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float sumX = 0.0f, sumY = 0.0f;
            for (int ky = -1; ky <= 1; ++ky) {
                for (int kx = -1; kx <= 1; ++kx) {
                    int py = std::min(std::max(y + ky, 0), height - 1);
                    int px = std::min(std::max(x + kx, 0), width - 1);
                    unsigned char val = blur[py * width + px];
                    sumX += val * Gx[ky + 1][kx + 1];
                    sumY += val * Gy[ky + 1][kx + 1];
                }
            }
            int mag = static_cast<int>(std::sqrt(sumX * sumX + sumY * sumY));
            out[y * width + x] = static_cast<unsigned char>(std::min(mag, 255));
        }
    }
}

// ==========================================
// 2. GPU KERNELS (NAIVE VS SHARED MEMORY)
// ==========================================
__global__ void rgbToGrayKernel(const unsigned char* __restrict__ rgb, unsigned char* __restrict__ gray, int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        int i = y * width + x;
        if (channels >= 3) {
            int idx = i * channels;
            gray[i] = static_cast<unsigned char>(0.299f * rgb[idx] + 0.587f * rgb[idx + 1] + 0.114f * rgb[idx + 2]);
        } else {
            gray[i] = rgb[i * channels];
        }
    }
}

// Naive Global Memory Convolutions
__global__ void gaussianBlurNaive(const unsigned char* __restrict__ gray, unsigned char* __restrict__ blur, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        const float gauss[3][3] = {{1/16.f, 2/16.f, 1/16.f}, {2/16.f, 4/16.f, 2/16.f}, {1/16.f, 2/16.f, 1/16.f}};
        float sum = 0.0f;
        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                int py = min(max(y + ky, 0), height - 1);
                int px = min(max(x + kx, 0), width - 1);
                sum += gray[py * width + px] * gauss[ky + 1][kx + 1];
            }
        }
        blur[y * width + x] = static_cast<unsigned char>(sum);
    }
}

__global__ void sobelEdgeNaive(const unsigned char* __restrict__ blur, unsigned char* __restrict__ out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        const int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
        const int Gy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
        float sumX = 0.0f, sumY = 0.0f;
        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                int py = min(max(y + ky, 0), height - 1);
                int px = min(max(x + kx, 0), width - 1);
                unsigned char val = blur[py * width + px];
                sumX += val * Gx[ky + 1][kx + 1];
                sumY += val * Gy[ky + 1][kx + 1];
            }
        }
        int mag = static_cast<int>(sqrtf(sumX * sumX + sumY * sumY));
        out[y * width + x] = static_cast<unsigned char>(min(mag, 255));
    }
}

// Optimized Shared Memory Tiled Convolutions (18x18 Tile with 1px Halo)
__device__ void loadSharedTile(const unsigned char* __restrict__ src, unsigned char tile[SHARED_W][SHARED_W], int width, int height) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int baseX = blockIdx.x * TILE_W - HALO;
    int baseY = blockIdx.y * TILE_W - HALO;

    for (int dy = ty; dy < SHARED_W; dy += TILE_W) {
        for (int dx = tx; dx < SHARED_W; dx += TILE_W) {
            int gx = min(max(baseX + dx, 0), width - 1);
            int gy = min(max(baseY + dy, 0), height - 1);
            tile[dy][dx] = src[gy * width + gx];
        }
    }
    __syncthreads();
}

__global__ void gaussianBlurShared(const unsigned char* __restrict__ gray, unsigned char* __restrict__ blur, int width, int height) {
    __shared__ unsigned char tile[SHARED_W][SHARED_W];
    loadSharedTile(gray, tile, width, height);

    int x = blockIdx.x * TILE_W + threadIdx.x;
    int y = blockIdx.y * TILE_W + threadIdx.y;
    if (x < width && y < height) {
        const float gauss[3][3] = {{1/16.f, 2/16.f, 1/16.f}, {2/16.f, 4/16.f, 2/16.f}, {1/16.f, 2/16.f, 1/16.f}};
        float sum = 0.0f;
        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                sum += tile[threadIdx.y + HALO + ky][threadIdx.x + HALO + kx] * gauss[ky + 1][kx + 1];
            }
        }
        blur[y * width + x] = static_cast<unsigned char>(sum);
    }
}

__global__ void sobelEdgeShared(const unsigned char* __restrict__ blur, unsigned char* __restrict__ out, int width, int height) {
    __shared__ unsigned char tile[SHARED_W][SHARED_W];
    loadSharedTile(blur, tile, width, height);

    int x = blockIdx.x * TILE_W + threadIdx.x;
    int y = blockIdx.y * TILE_W + threadIdx.y;
    if (x < width && y < height) {
        const int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
        const int Gy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
        float sumX = 0.0f, sumY = 0.0f;
        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                unsigned char val = tile[threadIdx.y + HALO + ky][threadIdx.x + HALO + kx];
                sumX += val * Gx[ky + 1][kx + 1];
                sumY += val * Gy[ky + 1][kx + 1];
            }
        }
        int mag = static_cast<int>(sqrtf(sumX * sumX + sumY * sumY));
        out[y * width + x] = static_cast<unsigned char>(min(mag, 255));
    }
}

// ==========================================
// 3. MAIN BENCHMARK DRIVER
// ==========================================
int main() {
    std::string inputDir = "data/input";
    std::string outputDir = "data/output";
    std::string csvPath = "results/benchmark.csv";

    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(inputDir)) {
        if (entry.is_regular_file()) files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());

    std::ofstream csv(csvPath);
    csv << "Filename,Width,Height,Megapixels,CPU_ms,GPU_Naive_Kernel_ms,GPU_Shared_Kernel_ms,GPU_H2D_ms,GPU_D2H_ms,Kernel_Speedup_vs_CPU,EndToEnd_Speedup_vs_CPU,MAE\n";

    dim3 blockSize(TILE_W, TILE_W);

    for (const auto& path : files) {
        int width, height, channels;
        unsigned char* h_rgb = stbi_load(path.string().c_str(), &width, &height, &channels, 0);
        if (!h_rgb) continue;

        size_t rgbBytes = width * height * channels;
        size_t grayBytes = width * height;
        double mp = (width * height) / 1e6;

        std::vector<unsigned char> h_out_cpu(grayBytes);
        std::vector<unsigned char> h_out_gpu(grayBytes);

        // 1. CPU Timing
        auto t0 = std::chrono::high_resolution_clock::now();
        processImageCPU(h_rgb, h_out_cpu.data(), width, height, channels);
        auto t1 = std::chrono::high_resolution_clock::now();
        float cpuMs = std::chrono::duration<float, std::milli>(t1 - t0).count();

        // GPU Allocations
        unsigned char *d_rgb, *d_gray, *d_blur, *d_out;
        CUDA_CHECK(cudaMalloc(&d_rgb, rgbBytes));
        CUDA_CHECK(cudaMalloc(&d_gray, grayBytes));
        CUDA_CHECK(cudaMalloc(&d_blur, grayBytes));
        CUDA_CHECK(cudaMalloc(&d_out, grayBytes));

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        float h2dMs = 0, naiveMs = 0, sharedMs = 0, d2hMs = 0;

        dim3 gridSize((width + TILE_W - 1) / TILE_W, (height + TILE_W - 1) / TILE_W);

        // H2D Transfer
        CUDA_CHECK(cudaEventRecord(start));
        CUDA_CHECK(cudaMemcpy(d_rgb, h_rgb, rgbBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&h2dMs, start, stop));

        // Warmup run
        rgbToGrayKernel<<<gridSize, blockSize>>>(d_rgb, d_gray, width, height, channels);
        CUDA_CHECK(cudaDeviceSynchronize());

        // 2. Naive GPU Kernels
        CUDA_CHECK(cudaEventRecord(start));
        rgbToGrayKernel<<<gridSize, blockSize>>>(d_rgb, d_gray, width, height, channels);
        gaussianBlurNaive<<<gridSize, blockSize>>>(d_gray, d_blur, width, height);
        sobelEdgeNaive<<<gridSize, blockSize>>>(d_blur, d_out, width, height);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&naiveMs, start, stop));

        // 3. Shared Memory Tiled GPU Kernels
        CUDA_CHECK(cudaEventRecord(start));
        rgbToGrayKernel<<<gridSize, blockSize>>>(d_rgb, d_gray, width, height, channels);
        gaussianBlurShared<<<gridSize, blockSize>>>(d_gray, d_blur, width, height);
        sobelEdgeShared<<<gridSize, blockSize>>>(d_blur, d_out, width, height);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&sharedMs, start, stop));

        // D2H Transfer
        CUDA_CHECK(cudaEventRecord(start));
        CUDA_CHECK(cudaMemcpy(h_out_gpu.data(), d_out, grayBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&d2hMs, start, stop));

        // Validation
        double diff = 0.0;
        for (size_t i = 0; i < grayBytes; ++i) diff += std::abs((int)h_out_cpu[i] - (int)h_out_gpu[i]);
        double mae = diff / grayBytes;

        std::string outPath = outputDir + "/edges_" + path.stem().string() + ".png";
        stbi_write_png(outPath.c_str(), width, height, 1, h_out_gpu.data(), width);

        float kernelSpeedup = cpuMs / sharedMs;
        float e2eSpeedup = cpuMs / (h2dMs + sharedMs + d2hMs);

        std::cout << path.filename().string() << " (" << width << "x" << height << ") | "
                  << "CPU: " << cpuMs << "ms | Naive GPU: " << naiveMs << "ms | Shared GPU: " << sharedMs
                  << "ms | Speedup: " << kernelSpeedup << "x | MAE: " << mae << std::endl;

        csv << path.filename().string() << "," << width << "," << height << "," << mp << ","
            << cpuMs << "," << naiveMs << "," << sharedMs << "," << h2dMs << "," << d2hMs << ","
            << kernelSpeedup << "," << e2eSpeedup << "," << mae << "\n";

        CUDA_CHECK(cudaFree(d_rgb)); CUDA_CHECK(cudaFree(d_gray));
        CUDA_CHECK(cudaFree(d_blur)); CUDA_CHECK(cudaFree(d_out));
        stbi_image_free(h_rgb);
    }
    csv.close();
    return 0;
}
