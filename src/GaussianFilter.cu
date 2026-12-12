#include "GaussianFilter.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <memory>

namespace {

using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point start, Clock::time_point stop)
{
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

void checkCuda(cudaError_t status, const char* expression)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(expression) + ": " +
                                 cudaGetErrorString(status));
}

#define CUDA_CHECK(expr) checkCuda((expr), #expr)

// Small RAII helpers: memory and events are released even if a CUDA call fails.
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count)
    {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_),
                              count * sizeof(float)));
    }

    ~DeviceBuffer() { if (ptr_) cudaFree(ptr_); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* get() const noexcept { return ptr_; }

private:
    float* ptr_ = nullptr;
};

class CudaEvent {
public:
    CudaEvent() { CUDA_CHECK(cudaEventCreate(&event_)); }
    ~CudaEvent() { if (event_) cudaEventDestroy(event_); }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    cudaEvent_t get() const noexcept { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

__global__ void blurNaiveKernel(const float* in, float* out,
                                const float* weights, int W, int H)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H)
        return;

    // Implement the 5 x 5 Gaussian blur (one output per thread).
    // radius = 2; use the 25 normalized weights in row-major order.
    // Clamp each sampled x and y to [0,W-1] and [0,H-1].
    // Sum weighted pixels in float and store one result in out[y * W + x].
    // Replace the placeholder below with your calculation.

    float sum = 0.0f;
    constexpr int kRadius = GaussianFilter::kRadius;
    constexpr int kSize = GaussianFilter::kSize;
    for (int dy = -kRadius; dy <= kRadius; dy++) 
    {
        for (int dx = -kRadius; dx <= kRadius; dx++) 
        {
            const int index = (dy + kRadius) * kSize + dx + kRadius;
            int nx = max(0, min(x+dx, W-1));
            int ny = max(0, min(y+dy, H-1));
            sum += in[nx+ny*W]*weights[index];
        }
    }
    out[static_cast<std::size_t>(y) * W + x] = sum;
}
__global__ void blurTiledKernel(const float* in, float* out,
                               const float* weights, int W, int H)
{
    constexpr int kRadius = GaussianFilter::kRadius;
    constexpr int kSize = GaussianFilter::kSize;
    constexpr int kBlock = 16;
    constexpr int kTile = kBlock + 2 * kRadius;

    __shared__ float tile[kTile][kTile];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int blockX = blockIdx.x * kBlock;
    const int blockY = blockIdx.y * kBlock;

    const int tid = ty * blockDim.x + tx;

    // 1. Cooperative loading
    for (int i = tid; i < kTile * kTile;
         i += blockDim.x * blockDim.y)
    {
        int localX = i % kTile;
        int localY = i / kTile;

        int gx = blockX + localX - kRadius;
        int gy = blockY + localY - kRadius;

        int nx = max(0, min(gx, W - 1));
        int ny = max(0, min(gy, H - 1));

        tile[localY][localX] = in[ny * W + nx];
    }

    // 2. Ensure the entire tile has been loaded
    __syncthreads();

    // 3. Determine the output pixel
    const int x = blockX + tx;
    const int y = blockY + ty;

    if (x >= W || y >= H)
        return;

    // 4. Gaussian convolution using shared memory
    float sum = 0.0f;

    for (int dy = -kRadius; dy <= kRadius; dy++)
    {
        for (int dx = -kRadius; dx <= kRadius; dx++)
        {
            int index = (dy + kRadius) * kSize + dx + kRadius;

            sum += tile[ty + kRadius + dy]
                       [tx + kRadius + dx] * weights[index];
        }
    }

    out[y * W + x] = sum;
}

// Separable Convolution - Horizontal
__global__ void blurHorizontalKernel(
    const float* in, float* out,
    const float* weights, int W, int H)
{
    constexpr int kRadius = GaussianFilter::kRadius;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= W || y >= H)
        return;

    float sum = 0.0f;

    for (int dx = -kRadius; dx <= kRadius; dx++)
    {
        // 1. Compute neighbor x coordinate + 2. Clamp x coordinate
        int nx = max(0,min(x+dx, W-1));
        // 3. Fetch input pixel and corresponding weight
        // 4. Accumulate into sum
        sum += in[y*W+nx]*weights[dx+kRadius];
    }

    out[y * W + x] = sum;
}

// Separable Convolution -- Vertical
__global__ void blurVerticalKernel(
    const float* in, float* out,
    const float* weights, int W, int H)
{
    constexpr int kRadius = GaussianFilter::kRadius;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= W || y >= H)
        return;

    float sum = 0.0f;

    for (int dy = -kRadius; dy <= kRadius; dy++)
    {
        // TODO:
        // 1. Compute neighbor y coordinate
        // 2. Clamp y coordinate
        int ny = max(0,min(y+dy, H-1));
        // 3. Fetch input pixel and corresponding weight
        // 4. Accumulate into sum
        sum += in[ny*W+x]*weights[dy+kRadius];
    }

    out[y * W + x] = sum;
}

} // namespace

GaussianFilter::GaussianFilter()
{
    // Compute w(x,y) = exp(-(x^2+y^2)/(2*sigma^2)), then normalize.
    std::array<double, kSize * kSize> raw{};
    double total = 0.0;
    for (int dy = -kRadius; dy <= kRadius; ++dy) {
        for (int dx = -kRadius; dx <= kRadius; ++dx) {
            const int index = (dy + kRadius) * kSize + dx + kRadius;
            const double weight = std::exp(
                -(dx * dx + dy * dy) / (2.0 * kSigma * kSigma));
            raw[index] = weight;
            total += weight;
        }
    }
    for (std::size_t i = 0; i < raw.size(); ++i)
        weights_[i] = static_cast<float>(raw[i] / total);

    // Generate normalized 1D Gaussian weights for separable convolution
    std::array<double, kSize> raw1D{};
    double total1D = 0.0;

    for (int d = -kRadius; d <= kRadius; ++d)
    {
        double weight = std::exp(-(d * d) / (2.0 * kSigma * kSigma));

            raw1D[d + kRadius] = weight;
            total1D += weight;
    }

    // Normalize
    for (int i = 0; i < kSize; ++i) weights1D_[i] = static_cast<float>(raw1D[i] / total1D);

}

void GaussianFilter::validatePair(const Image& input, const Image& output)
{
    if (&input == &output)
        throw std::invalid_argument("Filtering requires separate buffers.");
    if (input.width() != output.width() || input.height() != output.height())
        throw std::invalid_argument("Input and output dimensions must match.");
}

void GaussianFilter::applyCPU(const Image& input, Image& output) const
{
    validatePair(input, output);

    const int W = input.width(); 
    const int H = input.height();
    const float* in = input.data();
    float* out = output.data();

    // TODO 1: Implement the serial CPU reference.
    // Traverse every (x,y); sum 25 weighted samples with clamp-to-edge.
    // Use weights_[(dy + kRadius) * kSize + (dx + kRadius)].
    // The output is normalized floating point, with no integer rounding.
    // std::clamp is available for boundary handling.
    // Remove the placeholder and throw statement after implementing.

    // row
    for(int y = 0; y < H; y++)
    {
        // col
        for(int x = 0; x < W; x++)
        {
            float sum = 0.0f;
            // kRadius=2: filter radius; kSize=5: filter size
            for (int dy = -kRadius; dy <= kRadius; dy++) 
            {
                for (int dx = -kRadius; dx <= kRadius; dx++) 
                {
                    const int index = (dy + kRadius) * kSize + dx + kRadius;
                    int nx = std::clamp(x+dx, 0, W-1);
                    int ny = std::clamp(y+dy, 0, H-1);
                    sum += in[nx+ny*W]*weights_[index];
                }
            }
            out[x+y*W] = sum;
        }
    }
    //throw std::logic_error("applyCPU is not implemented.");
}

GpuTiming GaussianFilter::applyGPU(const Image& input, Image& output,
                                     int warmups, int runs, bool usePinned, KernelMode kernelMode) const
{
    validatePair(input, output);
    if (warmups < 0 || runs <= 0)
        throw std::invalid_argument("Invalid benchmark repetition counts.");

    const int W = input.width();
    const int H = input.height();
    const std::size_t bytes = input.size() * sizeof(float);

    // Sep. Conv.
    const bool isSeparable = kernelMode == KernelMode::Separable;

    const std::size_t weightCount = isSeparable ? weights1D_.size() : weights_.size();

    // Allocate once, outside all timed regions.
    DeviceBuffer dInput(input.size());
    DeviceBuffer dOutput(input.size());
    DeviceBuffer dWeights(weights_.size());

    // Allocate intermediate buffer only for separable convolution
    std::unique_ptr<DeviceBuffer> dTemp;

    if (isSeparable) dTemp = std::make_unique<DeviceBuffer>(input.size());

    CudaEvent start;
    CudaEvent stop;

    // register 2 host buffers 
    if(usePinned)
    {
        CUDA_CHECK(cudaHostRegister(const_cast<float*>(input.data()), bytes, cudaHostRegisterDefault));
        CUDA_CHECK(cudaHostRegister(output.data(), bytes, cudaHostRegisterDefault));
    }

    // Filter weights are fixed configuration; upload them outside timing.
    const float* hostWeights = isSeparable ? weights1D_.data() : weights_.data();

    CUDA_CHECK(cudaMemcpy(dWeights.get(),hostWeights,weightCount * sizeof(float),cudaMemcpyHostToDevice));

    const dim3 block(16, 16);
    const dim3 grid((W - 1) / block.x + 1, (H - 1) / block.y + 1);

    auto launch = [&]() {
        if(kernelMode == KernelMode::Separable)
        {
            // Horizontal pass
            blurHorizontalKernel<<<grid, block>>>(
            dInput.get(),
            dTemp->get(),
            dWeights.get(),
            W, H);

            CUDA_CHECK(cudaGetLastError());

            // Vertical pass
            blurVerticalKernel<<<grid, block>>>(
            dTemp->get(),
            dOutput.get(),
            dWeights.get(),
            W, H);
        }
        else if(kernelMode == KernelMode::Tiled) blurTiledKernel<<<grid, block>>>(dInput.get(), dOutput.get(),
                                         dWeights.get(), W, H);

        else blurNaiveKernel<<<grid, block>>>(dInput.get(), dOutput.get(),
                                         dWeights.get(), W, H);
        CUDA_CHECK(cudaGetLastError());
    };

    auto pipeline = [&]() {
        CUDA_CHECK(cudaMemcpy(dInput.get(), input.data(), bytes,
                              cudaMemcpyHostToDevice));
        launch();
        // Blocking D2H copy waits for the kernel in the default stream.
        CUDA_CHECK(cudaMemcpy(output.data(), dOutput.get(), bytes,
                              cudaMemcpyDeviceToHost));
    };

    for (int i = 0; i < warmups; ++i)
        pipeline();

    // Kernel-only experiment: input is already resident on the device.
    CUDA_CHECK(cudaMemcpy(dInput.get(), input.data(), bytes,
                          cudaMemcpyHostToDevice));
    
    double kernelSum = 0.0;
    for (int i = 0; i < runs; ++i) {
        CUDA_CHECK(cudaEventRecord(start.get()));
        launch();
        CUDA_CHECK(cudaEventRecord(stop.get()));
        CUDA_CHECK(cudaEventSynchronize(stop.get()));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), stop.get()));
        kernelSum += ms;
    }

    // End-to-end experiment: H2D -> kernel -> D2H on each repetition.
    // Host wall-clock timing includes the synchronization and copy overhead.
    double totalSum = 0.0;
    for (int i = 0; i < runs; ++i) {
        const auto begin = Clock::now();
        pipeline();
        const auto end = Clock::now();
        totalSum += elapsedMs(begin, end);
    }
    if (usePinned)
    {
        //Unregister both host buffers
        CUDA_CHECK(cudaHostUnregister(const_cast<float*>(input.data())));
        CUDA_CHECK(cudaHostUnregister(output.data()));
    }

    return {kernelSum / runs, totalSum / runs};
}

void printCudaDeviceInfo()
{
    int device = 0;
    int runtimeVersion = 0;
    cudaDeviceProp properties{};

    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtimeVersion));

    std::cout << "Device: " << properties.name
              << " (sm_" << properties.major << properties.minor
              << ", " << properties.multiProcessorCount << " SMs)\n"
              << "CUDA runtime: " << runtimeVersion / 1000 << '.'
              << (runtimeVersion % 1000) / 10 << '\n';
}
