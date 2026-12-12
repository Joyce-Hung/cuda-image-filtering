#include "GaussianFilter.h"
#include "Image.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {

constexpr double kTolerance = 1.0e-4;
constexpr std::uint32_t kSeed = 4122;
constexpr int kWarmups = 3;
constexpr int kRuns = 10;

struct ErrorStats {
    double maxAbs = 0.0;
    double meanAbs = 0.0;
};

ErrorStats compare(const Image& a, const Image& b)
{
    if (a.width() != b.width() || a.height() != b.height())
        throw std::invalid_argument("Cannot compare different image sizes.");

    ErrorStats stats;
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float x = a.data()[i];
        const float y = b.data()[i];
        if (!std::isfinite(x) || !std::isfinite(y) ||
            x < -kTolerance || x > 1.0 + kTolerance ||
            y < -kTolerance || y > 1.0 + kTolerance)
            throw std::runtime_error("Invalid pixel result at index " +
                                     std::to_string(i));

        const double diff = std::abs(static_cast<double>(x) - y);
        stats.maxAbs = std::max(stats.maxAbs, diff);
        sum += diff;
    }
    stats.meanAbs = sum / static_cast<double>(a.size());
    return stats;
}

Image randomImage(int width, int height)
{
    Image image(width, height);
    std::mt19937 rng(kSeed);
    std::uniform_int_distribution<int> intensity(0, 255);
    for (std::size_t i = 0; i < image.size(); ++i)
        image.data()[i] = static_cast<float>(intensity(rng)) / 255.0f;
    return image;
}

// CPU-side expected response to an impulse well away from image boundaries.
// Computed independently from the formula, rather than using either blur.
Image expectedImpulse(int width, int height)
{
    Image expected(width, height);
    double norm = 0.0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx)
            norm += std::exp(-(dx * dx + dy * dy) / 2.0);
    }
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            const int x = width / 2 + dx;
            const int y = height / 2 + dy;
            expected.data()[static_cast<std::size_t>(y) * width + x] =
                static_cast<float>(
                    std::exp(-(dx * dx + dy * dy) / 2.0) / norm);
        }
    }
    return expected;
}
const char* kernelName(KernelMode mode)
{
    switch(mode)
    {
        case KernelMode::Naive: return "Naive";
        case KernelMode::Tiled: return "Tiled";
        case KernelMode::Separable: return "Separable";
    }
    return "Unknown";
}
bool runTest(const GaussianFilter& filter,
             const std::string& name,
             const Image& input,
             const Image* expected = nullptr)
{
    Image cpu(input.width(), input.height());
    Image gpu(input.width(), input.height());

    filter.applyCPU(input, cpu);

    bool allPass = true;

    for (KernelMode mode : {
        KernelMode::Naive,
        KernelMode::Tiled,
        KernelMode::Separable})
    {
        filter.applyGPU(input, gpu, 1, 1, false, mode);

        const ErrorStats error = compare(cpu, gpu);

        bool pass = error.maxAbs <= kTolerance;

        std::cout << std::scientific
                  << std::setprecision(6)
                  << name << " [" << kernelName(mode) << "]"
                  << ": max_abs=" << error.maxAbs
                  << ", mean_abs=" << error.meanAbs;

        if (expected)
        {
            const double cpuExpected =
                compare(cpu, *expected).maxAbs;

            const double gpuExpected =
                compare(gpu, *expected).maxAbs;

            pass = pass &&
                   cpuExpected <= kTolerance &&
                   gpuExpected <= kTolerance;
        }

        std::cout << " -> "
                  << (pass ? "PASS" : "FAIL")
                  << '\n';

        allPass &= pass;
    }

    return allPass;
}

bool runTests(const GaussianFilter& filter)
{
    bool allPass = true;

    // Constant image must remain unchanged, including its borders.
    const Image constant(31, 19, 0.5f);
    allPass &= runTest(filter, "Constant", constant, &constant);

    // An impulse gives the Gaussian's spatial response.
    Image impulse(17, 19);
    const int cx = impulse.width() / 2;
    const int cy = impulse.height() / 2;
    impulse.data()[static_cast<std::size_t>(cy) * impulse.width() + cx] = 1.0f;
    const Image expected = expectedImpulse(impulse.width(), impulse.height());
    allPass &= runTest(filter, "Impulse", impulse, &expected);

    // Both dimensions are not multiples of the CUDA block dimensions.
    const Image random = randomImage(37, 29);
    allPass &= runTest(filter, "Random (seed 4122)", random);

    // Every sample is clamped to the same pixel at the smallest image size.
    const Image onePixel(1, 1, 0.75f);
    allPass &= runTest(filter, "Single-pixel image", onePixel, &onePixel);

    std::cout << (allPass ? "All correctness tests PASS.\n"
                          : "Correctness tests FAILED.\n");
    return allPass;
}

double timeCPU(const GaussianFilter& filter, const Image& input,
               Image& output, int warmups, int runs)
{
    using Clock = std::chrono::steady_clock;
    for (int i = 0; i < warmups; ++i)
        filter.applyCPU(input, output);

    double total = 0.0;
    for (int i = 0; i < runs; ++i) {
        const auto begin = Clock::now();
        filter.applyCPU(input, output);
        const auto end = Clock::now();
        total += std::chrono::duration<double, std::milli>(end - begin).count();
    }
    return total / runs;
}

void requireCorrect(const ErrorStats& error)
{
    if (error.maxAbs > kTolerance)
        throw std::runtime_error("CPU/GPU maximum error exceeds 1e-4.");
}

double speedup(double cpuMs, double gpuMs)
{
    if (gpuMs <= 0.0)
        throw std::runtime_error("GPU timing is below timer resolution.");
    return cpuMs / gpuMs;
}

void runBenchmark(const GaussianFilter& filter, const std::string& csvPath, const std::string& memoryMode="both", int imageSize=0, const std::string& kernelSelection = "Naive")
{
    std::ofstream csv(csvPath);
    if (!csv)
        throw std::runtime_error("Cannot open CSV: " + csvPath);

    csv << "width,height,host_memory,kernel,cpu_ms,"
       "gpu_kernel_ms,gpu_total_ms,kernel_speedup,"
       "total_speedup,max_abs_error,mean_abs_error\n";
    csv << std::setprecision(10);

    std::cout << "Benchmark: " << kWarmups << " warm-up runs, "
              << kRuns << " timed runs (arithmetic mean)\n"
              << "Seed: " << kSeed << ", filter: 5x5, sigma: 1.0\n"
              << "Times in ms; I/O, allocations, and weight setup excluded.\n"
              << std::left << std::setw(14) << "Image"
              << std::setw(12) << "Host Memory"
              << std::setw(12) << "Kernel"
              << std::right << std::setw(14) << "CPU"
              << std::setw(14) << "GPU kernel"
              << std::setw(14) << "GPU total"
              << std::setw(15) << "Kernel speedup"
              << std::setw(15) << "Total speedup"
              << "  Check\n";

    for (int size : {512, 1024, 2048})
    {
        if (imageSize != 0 && size != imageSize) continue;

        const Image input = randomImage(size, size);

        Image cpu(size, size);
        Image gpu(size, size);

        const double cpuMs = timeCPU(filter, input, cpu, kWarmups, kRuns);

    for (bool usePinned : {false, true})
    {
        const char* memoryName =
            usePinned ? "Pinned" : "Pageable";

        if (memoryMode != "both" &&
            memoryMode != memoryName)
            continue;

        for (KernelMode kernelMode : {
            KernelMode::Naive,
            KernelMode::Tiled,
            KernelMode::Separable})
        {
            const char* name = kernelName(kernelMode);

            if (kernelSelection != "all" &&
                kernelSelection != name)
                continue;

            const GpuTiming timing =
                filter.applyGPU(
                    input, gpu, kWarmups, kRuns,
                    usePinned, kernelMode);

            const ErrorStats error = compare(cpu, gpu);
            requireCorrect(error);

            const double kernelSpeedup =
                speedup(cpuMs, timing.kernelMs);

            const double totalSpeedup =
                speedup(cpuMs, timing.totalMs);

            std::cout << std::left << std::setw(14)
                      << (std::to_string(size) + "x" +
                          std::to_string(size))
                      << std::setw(12) << memoryName
                      << std::setw(12) << name
                      << std::right << std::fixed
                      << std::setprecision(6)
                      << std::setw(14) << cpuMs
                      << std::setw(14) << timing.kernelMs
                      << std::setw(14) << timing.totalMs
                      << std::setw(15) << kernelSpeedup
                      << std::setw(15) << totalSpeedup
                      << "  PASS\n";

            csv << size << ',' << size << ','
                << memoryName << ',' << name << ','
                << cpuMs << ','
                << timing.kernelMs << ','
                << timing.totalMs << ','
                << kernelSpeedup << ','
                << totalSpeedup << ','
                << error.maxAbs << ','
                << error.meanAbs << '\n';
            }
        }
    }

    csv.close();
    if (!csv)
        throw std::runtime_error("Failed to write benchmark CSV.");
    std::cout << "Wrote " << csvPath << '\n';
}

void filterImage(const GaussianFilter& filter, const std::string& inputPath,
                 const std::string& prefix)
{
    const Image input = Image::loadPGM(inputPath);
    Image cpu(input.width(), input.height());
    Image gpu(input.width(), input.height());

    filter.applyCPU(input, cpu);
    filter.applyGPU(input, gpu);
    const ErrorStats error = compare(cpu, gpu);

    std::cout << "Image: " << input.width() << 'x' << input.height() << '\n'
              << std::scientific << std::setprecision(6)
              << "Max absolute error: " << error.maxAbs << '\n'
              << "Mean absolute error: " << error.meanAbs << '\n';
    requireCorrect(error);
    std::cout << "CPU/GPU comparison: PASS\n";

    // Only quantize back to 8-bit after floating-point validation.
    cpu.savePGM(prefix + "_cpu.pgm");
    gpu.savePGM(prefix + "_gpu.pgm");
    std::cout << "Wrote " << prefix << "_cpu.pgm and "
              << prefix << "_gpu.pgm\n";
}

void usage(const char* program)
{
    std::cout << "Usage:\n"
              << "  " << program << " --test\n"
              << "  " << program << " --benchmark [results.csv]\n"
              << "  " << program << " --image input.pgm output_prefix\n";
}

} // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && std::string(argv[1]) == "--help") {
        usage(argv[0]);
        return 0;
    }
    const std::string mode = argc > 1 ? argv[1] : "";
    const bool valid =
        (mode == "--test" && argc == 2) ||
        (mode == "--benchmark" && (argc == 2 || argc == 3)) ||
        (mode == "--profile-memory" && argc == 3 && (std::string(argv[2]) == "Pageable" || std::string(argv[2]) == "Pinned")) || 
        (mode == "--benchmark-kernels" &&(argc == 2 || argc == 3)) || 
        (mode == "--profile-kernel" && argc == 3 && (std::string(argv[2]) == "Naive" || std::string(argv[2]) == "Tiled" || std::string(argv[2]) == "Separable")) ||
        (mode == "--image" && argc == 4);
    if (!valid) {
        usage(argv[0]);
        return 2;
    }

    try {
        printCudaDeviceInfo();
        const GaussianFilter filter;

        if (mode == "--test")
            return runTests(filter) ? 0 : 1;
        if (mode == "--benchmark")
            runBenchmark(filter, argc == 3 ? argv[2] : "benchmark.csv");
        else if (mode == "--profile-memory")
        {
            const std::string memoryMode = argv[2];
            runBenchmark(filter,"results/profile_" + memoryMode + ".csv", memoryMode, 2048);
        }
        else if (mode == "--benchmark-kernels")
        {
            runBenchmark(filter,argc == 3 ? argv[2] : "results/benchmark_kernels.csv","Pinned",0,"all");
        }
        else if (mode == "--profile-kernel")
        {
            const std::string name = argv[2];

            runBenchmark(filter,"results/profile_" + name + ".csv","Pinned",2048,name);
        }
        else filterImage(filter, argv[2], argv[3]);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
