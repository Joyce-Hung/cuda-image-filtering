#pragma once

#include "Image.h"

#include <array>
enum class KernelMode
{
    Naive,
    Tiled,
    Separable
};
struct GpuTiming {
    double kernelMs = 0.0;
    double totalMs = 0.0;
};

class GaussianFilter {
public:
    static constexpr int kSize = 5;
    static constexpr int kRadius = kSize / 2;
    static constexpr float kSigma = 1.0f;

    GaussianFilter();

    // Both functions write to an already allocated, separate output image.
    void applyCPU(const Image& input, Image& output) const;

    // Average of 'runs' timed runs, after full-pipeline warm-up.
    // totalMs includes H2D + filtering + D2H, but not allocation or file I/O.
    GpuTiming applyGPU(const Image& input, Image& output,
                       int warmups = 1, int runs = 1, bool usePinned=false, KernelMode kernelMode = KernelMode::Naive) const;

private:
    std::array<float, kSize * kSize> weights_{};
    std::array<float, kSize> weights1D_{};
    static void validatePair(const Image& input, const Image& output);
};

// Prints the actual CUDA device and runtime version.
void printCudaDeviceInfo();
