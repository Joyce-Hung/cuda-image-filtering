[![CUDA Build](https://github.com/Joyce-Hung/cuda-image-filtering/actions/workflows/cuda-build.yml/badge.svg)](https://github.com/Joyce-Hung/cuda-image-filtering/actions/workflows/cuda-build.yml)
# CUDA-Accelerated Image Filtering and Performance Analysis

A CUDA-based image filtering project exploring GPU optimization,
memory transfer efficiency, and kernel performance analysis.

**Technologies:** C++, CUDA, CMake, Python, NVIDIA Nsight

## 1. Project overview and statement of work

This project implements a C++/CUDA application for Gaussian filtering of grayscale PGM images. The objective is to compare a serial CPU implementation with GPU implementations, verify numerical correctness, and investigate the effects of arithmetic complexity, GPU memory access, and host/device data movement on performance.

The application uses a normalized 5×5 Gaussian filter with a standard deviation of 1.0. Pixels are represented in FP32 on the interval [0, 1], and clamp-to-edge boundary handling is applied to all implementations. The CPU implementation serves as the reference. The filtering computation is implemented directly in C++ and CUDA without using an image-filtering library.

The completed implementation includes:

- Serial CPU Gaussian convolution.
- Naive CUDA convolution (one thread per output pixel).
- Shared-memory tiled CUDA convolution using 16×16 output tiles and a 20×20 shared-memory tile with halo pixels.
- Two-pass separable CUDA convolution using a device-resident intermediate buffer.
- Pageable and pinned host-memory transfer modes.
- Synthetic and real-image correctness validation, timing, and CSV output.
- GPU performance analysis using NVIDIA Nsight Systems and Nsight Compute.

This is an individual project. The work includes application design, CUDA kernel implementation, correctness testing, performance measurement, analysis, documentation, and demonstration.

## 2. Source code and custom classes

| Source file | Responsibility |
|---|---|
| `src/Image.h`, `src/Image.cpp` | Custom `Image` class: image dimensions, row-major FP32 pixel storage, binary P5 PGM input/output, normalization and conversion back to 8-bit output. |
| `src/GaussianFilter.h`, `src/GaussianFilter.cu` | Custom `GaussianFilter` class: Gaussian weight generation, serial CPU reference, CUDA kernel selection, device buffers, host-memory registration and performance timing. |
| `src/main.cpp` | Command-line interface, correctness checks, benchmark execution, CSV reporting, and image processing demonstration. |
| `CMakeLists.txt` | C++17/CUDA17 build configuration with the H100 target (sm_90). |
| `load_build.sh` | Convenience script for the PACE-ICE build. |
| `gen_img.py` | Prepares the three sample PGM images from scikit-image. |
| `run_img.sh` | Processes the three sample images into the output directory. |
| `profile_kernels.sh` | Collects hardware counters for Naive, Tiled, and Separable kernels. |

The GPU kernels are `blurNaiveKernel`, `blurTiledKernel`, `blurHorizontalKernel`, and `blurVerticalKernel`. The separable mode launches the latter two in the same CUDA stream, so the vertical pass reads the completed horizontal result. Device memory and CUDA events are managed by helper classes.

## 3. Environment and dependencies

| Component | Configuration |
|---|---|
| Operating system | Red Hat Enterprise Linux 9.8 (64-bit), PACE-ICE |
| GPU | NVIDIA H100 80 GB HBM3, compute capability 9.0, 132 SMs |
| CPU | Intel Xeon Platinum 8462Y+ (host recorded in the Nsight Compute profiling report) |
| CUDA | CUDA Toolkit 12.9 series; program reports CUDA runtime 12.9 |
| Build tools | CMake 3.18 or newer; C++17-compatible GNU host compiler and NVCC |
| GPU compiler target | `sm_90` |

A PACE-ICE GPU compute-node allocation is required to execute the CUDA application. Use an H100 allocation to reproduce the reported performance conditions. Other hardware may produce different timing results.

Application dependencies:

- [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) — CUDA compilation and runtime.
- [CMake](https://cmake.org/) — build configuration.
- [GNU Compiler Collection](https://gcc.gnu.org/) — C++ host compiler.
- The C++ standard library.

The compiled application has no external image-processing library dependency. The following Python packages are used only for optional image preparation or offline analysis, not the C++/CUDA filtering implementation:

- [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html) — sample photographs/textures.
- [Pillow](https://pillow.readthedocs.io/) — converting source images to grayscale PGM.
- [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/) and [Matplotlib](https://matplotlib.org/) — offline analysis and plots.

The profiling tools are [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems) and [NVIDIA Nsight Compute](https://developer.nvidia.com/nsight-compute). Profiling is optional for running the application.

## 4. Build on PACE-ICE

From the project root, on an allocated GPU compute node:

```bash
module load cuda
nvidia-smi
nvcc --version
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build -j
mkdir -p images output results
```

Alternatively, use the included build script: `bash load_build.sh`. Configure and compile using the same build directory (`build`). If running the script as a child shell, load CUDA in the terminal that will execute the program as shown above.

To record the local software versions, run `cat /etc/os-release`, `g++ --version`, `cmake --version`, and `nvcc --version`.

## 5. Run the program and reproduce the demonstration

### A. Correctness tests

```bash
./build/final_project --test
```

This tests constant images, a centered bright-pixel impulse, reproducible random images, and a single-pixel image. Each test compares the Naive, Tiled, and Separable results with the serial CPU reference. Constant, impulse, and single-pixel tests also compare with known expected values. The expected result is PASS for all 12 test combinations.

The numerical pass criterion is maximum absolute error ≤ 1e-4 before converting the float results back to 8-bit PGM. The program computes both maximum and mean absolute error.

### B. Filter actual images

Sample P5 grayscale inputs are supplied in the images directory (camera, brick and Chelsea). The following commands produce CPU and GPU output images in a separate demonstration directory and report the numerical comparison without overwriting the original outputs:

```bash
mkdir -p demo/output demo/results

./build/final_project --image images/camera.pgm demo/output/camera
./build/final_project --image images/brick.pgm demo/output/brick
./build/final_project --image images/chelsea.pgm demo/output/chelsea
```

If the camera input is named `sample.pgm`, use `images/sample.pgm` in the first command instead. The output prefix determines the output filenames.

Expected demonstration outputs are `demo/output/camera_cpu.pgm` and `demo/output/camera_gpu.pgm`, with corresponding CPU and GPU files for the brick and Chelsea inputs. Open the original and filtered images in a PGM-capable viewer to inspect the Gaussian blur. The supplied `run_img.sh` writes to the original `output/` directory; use the commands above when preserving the recorded outputs.

If input images need to be regenerated, run `gen_img.py` in a Python environment with scikit-image and Pillow installed. No Python environment is necessary when using the supplied PGM images. All source photos are converted to 8-bit grayscale so they can be saved as binary P5 PGM.

### C. Compare pageable and pinned memory

```bash
mkdir -p demo/results
./build/final_project --benchmark demo/results/benchmark_memory.csv
```

The memory benchmark uses the Naive kernel in both modes and tests 512×512, 1024×1024 and 2048×2048 images. It prints CPU time, GPU kernel time, GPU total processing time, speedups, and correctness status, and writes the error statistics and timing results to CSV.

### D. Compare GPU kernels

```bash
mkdir -p demo/results
./build/final_project --benchmark-kernels demo/results/benchmark_kernels.csv
```

This benchmark holds pinned host memory constant and compares Naive, Tiled, and Separable kernels at the three image sizes. Each row is independently checked against the same CPU reference. Nine rows are expected. The output CSV files use new names to preserve the original measured results.

For the video demonstration, run the correctness tests, filter the camera image, run the memory and kernel benchmarks, and display the saved performance plots. Use the commands above with demo/output and demo/results so previously recorded outputs are preserved. Profiling reports and plots can be shown from the completed experiments; they do not need to be regenerated.

## 6. Performance measurement methodology

- Synthetic images: 512×512, 1024×1024, and 2048×2048, seed 4122.
- Filter: normalized 5×5 Gaussian, sigma = 1.0.
- CUDA blocks: 16×16 threads; one thread per output pixel.
- Three warm-up runs and ten timed iterations per benchmark execution.
- Serial CPU time: host steady-clock timer.
- GPU kernel time: CUDA events; the separable time covers both launches.
- GPU total time: host steady-clock timer for H2D + kernel execution + D2H, including related runtime and synchronization costs.
- File I/O, allocation, host-memory registration/unregistration and one-time weight setup are outside the timed regions.
- Kernel comparison results below are the mean of three separate benchmark executions. Numerical errors are calculated on FP32 results before output conversion.
- Nsight profiling measurements are diagnostic and are kept separate from the ordinary benchmark timings.

## 7. Measured results

### Initial CPU versus GPU benchmark (pageable host memory)

| Image | CPU (ms) | GPU kernel (ms) | GPU total (ms) | Kernel speedup vs. CPU | Total speedup vs. CPU |
|---|---:|---:|---:|---:|---:|
| 512×512 | 4.215041 | 0.008749 | 0.163578 | 481.79× | 25.77× |
| 1024×1024 | 16.611533 | 0.016586 | 0.508440 | 1001.56× | 32.67× |
| 2048×2048 | 64.636803 | 0.049709 | 1.864181 | 1300.31× | 34.67× |

Kernel-only acceleration is substantially larger than total processing acceleration because total processing includes transfers and runtime overhead.

### Pinned-memory optimization (controlled Naive-kernel comparison)

| Image | Pageable total (ms) | Pinned total (ms) | Pinned speedup vs. Pageable |
|---|---:|---:|---:|
| 512×512 | 0.173793 | 0.064579 | 2.69× |
| 1024×1024 | 0.511971 | 0.187262 | 2.73× |
| 2048×2048 | 1.882163 | 0.711167 | 2.65× |

Pinned memory reduced total processing time by approximately 62–63%. The Naive kernel time was essentially unchanged. The fixed-size Nsight Systems summaries show reductions of 64.9% in the reported H2D mean and 59.8% in D2H mean at 2048×2048. The H2D summary includes a small Gaussian-weight transfer.

### Kernel optimization (three-run means; pinned host memory)

| Image | CPU (ms) | Naive kernel (µs) | Tiled kernel (µs) | Separable kernel (µs) | Separable speedup vs. Naive |
|---|---:|---:|---:|---:|---:|
| 512×512 | 4.193 | 8.574 | 8.306 | 8.947 | 0.96× |
| 1024×1024 | 19.391 | 16.614 | 16.923 | 13.236 | 1.26× |
| 2048×2048 | 64.335 | 49.328 | 51.819 | 38.673 | 1.28× |

At 2048×2048, Separable reduces mean kernel time by 21.6%. The corresponding mean total GPU times are 0.685969 ms (Naive), 0.692117 ms (Tiled), and 0.680407 ms (Separable). The Separable total-time improvement is only approximately 0.8%, within the observed run-to-run variation. Data transfer remains the dominant cost for a single-image execution.

The Nsight Compute analysis found that Naive already has a 91.74% L1/TEX cache hit rate, and Naive and Tiled record nearly identical DRAM read volumes. Tiling introduces bank conflicts and barrier stalls, which helps explain why its kernel does not improve latency at the largest size. Separable reduces the number of weighted taps from 25 to 10 and the combined global load requests by 60%, despite requiring an intermediate image and a second kernel launch.

### Numerical correctness

All 27 recorded kernel-comparison benchmark rows meet the maximum-error tolerance of 1e-4. The largest observed maximum absolute error is 3.5763e-7, and the largest mean absolute error is 4.5841e-8.

The recorded real-image comparisons also pass:

| Image | Dimensions | Max absolute error | Mean absolute error |
|---|---:|---:|---:|
| Camera | 512×512 | 2.384186e-7 | 1.425428e-8 |
| Brick | 512×512 | 1.788139e-7 | 1.148828e-8 |
| Chelsea | 451×300 | 1.788139e-7 | 1.306079e-8 |

See [Performance_Analysis.md](GPU_Performance_Analysis/Performance_Analysis.md) for detailed results, hardware counters, limitations, and references.

- [Baseline performance figure](GPU_Performance_Analysis/figures/01_baseline.png)
- [Pinned memory figure](GPU_Performance_Analysis/figures/02_pinned_memory.png)
- [Kernel comparison figure](GPU_Performance_Analysis/figures/03_kernel_comparison.png)
- [Hardware-counter analysis figure](GPU_Performance_Analysis/figures/04_hardware_counters.png)

## 8. Optional profiling reproduction

The original profiling reports are preserved under results. The program also supports isolated 2048×2048 experiments:

```bash
./build/final_project --profile-memory Pageable
./build/final_project --profile-memory Pinned
./build/final_project --profile-kernel Naive
./build/final_project --profile-kernel Tiled
./build/final_project --profile-kernel Separable
```

Example Nsight Systems capture using a new report name:

```bash
nsys profile --trace=cuda --sample=none --cpuctxsw=none \
    -o results/reproduced_pinned \
    ./build/final_project --profile-memory Pinned

nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum \
    results/reproduced_pinned.nsys-rep
```

The supplied profile_kernels.sh records Nsight Compute sections for all three modes, including both Separable passes. To regenerate reports, use distinct output names to preserve the original reports. Hardware counter access depends on the compute-node permissions. Existing compressed Nsight Compute reports can be viewed without rerunning the application:

```bash
ncu --import results/ncu/naive.ncu-repz --page details
ncu --import results/ncu/tiled.ncu-repz --page details
ncu --import results/ncu/separable.ncu-repz --page details
```

## 9. Rreproducibility

The repository includes the complete source code, CMake configuration, build and execution scripts, sample input images, benchmark results, profiling data, and performance analysis.

The commands provided in Section 5 can be used to build and run the project on a compatible CUDA-enabled system.

The benchmark results and profiling reports were collected on an NVIDIA H100 80GB GPU using CUDA 12.9 on the Georgia Tech PACE-ICE environment. Performance results may vary depending on the GPU architecture, driver, and system configuration.

| General grading criterion | Where to verify |
|---|---|
| Project functions as described in the preliminary statement of work | Sections 5–7: image processing, correctness tests, measured performance, sample outputs. |
| Custom classes | Section 2 and the Image and GaussianFilter source files. |
| At least one course special topic | Section 2 and CUDA kernels in GaussianFilter.cu: GPU computing with CUDA. |
| Clear self-documenting coding style | Source files with named classes, functions, explicit kernel selection, and comments describing memory handling and synchronization. |

## 10. Resources and acknowledgments

- [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [NVIDIA Nsight Systems documentation](https://docs.nvidia.com/nsight-systems/)
- [NVIDIA Nsight Compute documentation](https://docs.nvidia.com/nsight-compute/)
- [scikit-image sample images](https://scikit-image.org/docs/stable/api/skimage.data.html) (camera, brick, and Chelsea)


