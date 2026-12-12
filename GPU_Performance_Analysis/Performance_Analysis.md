# CUDA-Accelerated Image Filtering — Performance Analysis

**En-Chia Hung | ECE 6122**

## Experimental setup and correctness

The reported GPU experiments used an NVIDIA H100 80 GB HBM3 (sm_90, 132 SMs) with CUDA runtime 12.9. The filter is a normalized 5×5 Gaussian with sigma = 1.0 and clamp-to-edge boundary handling. Synthetic FP32 grayscale images use seed 4122. The CUDA implementations use 16×16 thread blocks and preallocated device buffers. Timing excludes file I/O, buffer allocation, memory registration/unregistration, and one-time weight setup.

Each benchmark execution used three warm-up iterations followed by ten timed iterations. The kernel-comparison results below aggregate three benchmark executions: the mean and sample standard deviation of their run means. Kernel-only measurements use CUDA events; total GPU processing time includes H2D, kernel execution, and D2H, measured with a host timer. Separable kernel time includes both passes. Profiling data is used for diagnosis, not substituted for the benchmark timings.

All 27 kernel-comparison benchmark rows satisfy the 1e-4 maximum absolute error tolerance against the serial CPU reference. The largest observed maximum absolute difference is 3.5763e-7 (Separable); the largest reported mean absolute difference is 4.5841e-8. Naive and Tiled produce identical error statistics in the recorded runs. The slightly larger Separable differences are consistent with the changed order of FP32 arithmetic and rounding of the one-dimensional intermediate results. These errors are measured before PGM quantization.

## 1. Baseline GPU acceleration

| Image | Serial CPU (ms) | Naive GPU kernel (ms) | GPU total (ms) | Kernel speedup vs. CPU | Total speedup vs. CPU |
|---|---:|---:|---:|---:|---:|
| 512² | 4.2150 | 0.008749 | 0.163578 | 481.79× | 25.77× |
| 1024² | 16.6115 | 0.016586 | 0.508440 | 1001.56× | 32.67× |
| 2048² | 64.6368 | 0.049709 | 1.864181 | 1300.31× | 34.67× |

![Initial pageable-memory benchmark](figures/01_baseline.png)

The initial pageable-memory experiment shows substantial kernel acceleration but much smaller end-to-end acceleration. Including transfers and host-side overhead is necessary for evaluating the practical benefit of GPU offloading. At 2048² the kernel time corresponds to only about 2.7% of measured GPU total time; because these timings are collected in separate loops, this fraction is an approximation rather than a direct decomposition of a single execution.

## 2. Host/device data movement: pageable versus pinned

The same Naive kernel, input data, and image sizes were used for a controlled memory experiment. Registering the existing host input and output buffers enables an optimized DMA transfer path, avoiding staging overhead associated with pageable host buffers. Registration and unregistration are outside the timed region; the comparison represents reusable buffers.

| Image | Pageable total (ms) | Pinned total (ms) | Total speedup | Time reduction |
|---|---:|---:|---:|---:|
| 512² | 0.173793 | 0.064579 | 2.69× | 62.84% |
| 1024² | 0.511971 | 0.187262 | 2.73× | 63.42% |
| 2048² | 1.882163 | 0.711167 | 2.65× | 62.22% |

At 2048², GPU kernel latency is essentially unchanged (49.376 versus 49.466 µs), supporting the conclusion that the improvement comes from the data-movement path rather than a modified convolution kernel. The measured processing speedup relative to the serial CPU is 90.02× for the pinned-memory run at this size.

The fixed-size Nsight Systems experiments recorded the following GPU memory-operation latencies.

| Transfer | Pageable reported mean (µs) | Pinned reported mean (µs) | Reduction |
|---|---:|---:|---:|
| H2D (15 events) | 899.118 | 315.652 | 64.9% |
| D2H (13 events) | 853.773 | 343.242 | 59.8% |

The H2D summary includes one small weight transfer in addition to 14 image-sized copies. Assuming the shortest event is the weight copy (1.536 µs for Pageable; 1.504 µs for Pinned), the estimated image-only H2D mean times are 963.231 and 338.091 µs. Each 2048² FP32 image occupies 16 MiB, giving the following bandwidths in decimal GB/s.

| Transfer | Pageable | Pinned |
|---|---:|---:|
| H2D (estimated image-only) | 17.42 GB/s | 49.62 GB/s |
| D2H | 19.65 GB/s | 48.88 GB/s |

![Pinned memory comparison](figures/02_pinned_memory.png)

The H2D image-only bandwidth is an estimate based on program flow; the supplied summary does not contain individual byte counts. The assumption can be confirmed with the Nsight Systems cuda_gpu_trace report. GPU memory-operation time recorded by the profiler is distinct from the host-side CUDA API latency, which can also include staging and synchronization overhead.

## 3. Kernel-level comparison

With pinned host memory held constant, the three kernels were compared across three separate benchmark executions. The table reports kernel time in microseconds; the ± value is the sample standard deviation across the three run means, rather than the variability of individual iterations.

| Image | Naive (µs) | Tiled (µs) | Separable (µs) | Tiled speedup vs. Naive | Separable speedup vs. Naive |
|---|---:|---:|---:|---:|---:|
| 512² | 8.574 ± 0.062 | 8.306 ± 0.104 | 8.947 ± 0.328 | 1.032× | 0.958× |
| 1024² | 16.614 ± 0.154 | 16.923 ± 0.070 | 13.236 ± 0.113 | 0.982× | 1.255× |
| 2048² | 49.328 ± 0.320 | 51.819 ± 0.132 | 38.673 ± 0.365 | 0.952× | 1.276× |

| Image | Naive GPU total (ms) | Tiled GPU total (ms) | Separable GPU total (ms) |
|---|---:|---:|---:|
| 512² | 0.066406 | 0.065711 | 0.068259 |
| 1024² | 0.190966 | 0.191490 | 0.184806 |
| 2048² | 0.685969 | 0.692117 | 0.680407 |

![Three-run kernel comparison](figures/03_kernel_comparison.png)

Separable convolution is faster than Naive in all three runs at 1024² and 2048², but slower at 512². Its 2048² kernel time is reduced by 21.6%, equivalent to 1.276× acceleration. It performs 10 rather than 25 weighted taps per output pixel, but needs two launches and an intermediate GPU buffer. For small workloads these additional costs can offset the arithmetic savings.

Tiled is approximately 3.1% faster at 512², but approximately 5.0% slower at 2048² in terms of execution time. The slowdown at 2048² appears in all three benchmark executions.

## 4. Hardware-counter analysis

Nsight Compute profiled one launch each of Naive, Tiled, Horizontal, and Vertical on the same 2048² workload. Grid size is 128×128 blocks and block size is 16×16 threads for all four. The following counters are per profiled launch; the two Separable passes must be combined when discussing that implementation. Profile durations differ from CUDA-event benchmark timings because of profiling and replay behavior.

| Hardware metric | Naive | Tiled | Horizontal | Vertical |
|---|---:|---:|---:|---:|
| Profiled duration (µs) | 46.432 | 48.928 | 16.736 | 16.704 |
| Global load requests at L1/TEX (million) | 6.554 | 3.490 | 1.311 | 1.311 |
| Global load sectors at L1/TEX (million) | 21.579 | 4.745 | 4.317 | 3.276 |
| L1/TEX sector hit rate (%) | 91.74 | 65.46 | 67.60 | 69.00 |
| L2 sector hit rate (%) | 74.43 | 76.02 | 73.30 | 61.28 |
| Recorded DRAM reads (MB) | 16.786 | 16.785 | 16.783 | 16.782 |
| Recorded DRAM writes (MB) | 4.088 | 4.289 | 3.376 | 3.636 |
| Recorded DRAM read+write rate (GB/s) | 449.6 | 430.7 | 1204.6 | 1222.3 |
| DRAM active throughput (% of peak) | 13.42 | 12.86 | 35.98 | 36.54 |
| SM throughput (% of peak) | 56.69 | 57.42 | 42.78 | 43.37 |
| Achieved occupancy (%) | 80.99 | 92.27 | 74.56 | 76.21 |
| Registers/thread | 32 | 32 | 30 | 28 |
| Static shared bytes/block | 0 | 1600 | 0 | 0 |
| Shared-memory bank conflicts (million) | 0 | 3.406 | 0 | 0 |
| Barrier stall ratio | 0 | 6.41 | 0 | 0 |
| MIO throttle stall ratio | 2.61 | 11.53 | 0.61 | 0.57 |

![Hardware performance counters](figures/04_hardware_counters.png)

### Why did shared-memory tiling fail to accelerate the largest image?

Tiling lowers global load requests at L1/TEX by 46.7%. However, Naive already achieves a 91.74% L1/TEX sector hit rate, and both kernels record almost the same DRAM read volume (approximately 16.79 MB). This indicates that many redundant Naive loads are already serviced by the cache hierarchy rather than off-chip memory. Reducing the number of global-memory requests does not guarantee a similar reduction in HBM traffic.

The Tiled report additionally contains 3,405,847 shared-memory bank conflicts, a barrier-stall ratio of 6.41, and a higher MIO-throttle stall ratio (11.53 versus 2.61). These measurements support the hypothesis that shared-memory access and synchronization costs offset the reduced global load requests. Achieved occupancy is actually higher for Tiled, showing that occupancy alone cannot predict kernel performance.

With the current 16×16 block, a warp spans two 16-thread image rows. The shared tile has a row stride of 20 floats, which can produce overlapping bank addresses for the two half-warps. This access pattern is a plausible source of the observed conflicts; a controlled block-shape or padding experiment would be needed to isolate its exact contribution. A 32×8 block is a possible future experiment.

### Why does separable convolution win at the larger size?

The Horizontal and Vertical launches together issue 2.621 million global load requests, 60% fewer than Naive's 6.554 million. Their combined profiled duration is 33.440 µs, compared with 46.432 µs for Naive. Nevertheless, their recorded DRAM read volumes add to approximately 33.56 MB (versus 16.79 MB for Naive), consistent with an intermediate image and profiling the passes in isolation. The runtime reduction demonstrates the benefit of reducing algorithmic work and on-chip load pressure even when intermediate storage adds traffic.

The independent Nsight Systems trace confirms that both passes are present:

| GPU kernel | Instances | Average (µs) |
|---|---:|---:|
| Horizontal | 23 | 18.990 |
| Vertical | 23 | 16.281 |
| Sum of average durations | — | 35.271 |

Each direction has 23 launches (3 warm-up, 10 kernel-only, 10 total-processing iterations), and the profile contains 15 H2D operations and 13 D2H operations. No extra host/device copy is needed between the passes. The intermediate remains device-resident.

The two reports should not be compared as if their cache states and timing boundaries were identical. Nsight Compute's default replay can clear caches and alter the normal producer–consumer cache reuse between Horizontal and Vertical. Recorded DRAM writes can also exclude dirty cache lines written back after the measured kernel. The counters are diagnostic evidence, not a literal accounting of all algorithm-level bytes. Percentages and stall ratios are per-launch quantities and must not be added across passes.

## 5. End-to-end bottleneck and conclusion

At 2048², Naive's mean kernel time is 49.328 µs versus a mean total GPU processing time of 685.969 µs. This is approximately 7.19% of total time. Amdahl's Law gives an illustrative upper speedup bound of 1/(1 − 0.0719) ≈ 1.077 if kernel time could be eliminated while all other costs remained fixed.

Separable saves approximately 10.655 µs of kernel time, but measured mean total time decreases by only 5.56 µs (0.81%). The 2048² total-time difference is small relative to across-run variability (approximately 15–16 µs); one of the three runs actually shows a higher Separable total time. This supports a robust kernel-level improvement, but not a strong claim of a consistent end-to-end speedup at that size.

Pinned host memory is the largest measured end-to-end improvement, reducing total processing time by 62–63% across the tested sizes. Separable convolution provides a stable ~1.28× kernel-level speedup at 2048² by reducing weighted operations. Tiling offers valuable insight into how cache effectiveness, bank conflicts, synchronization, and occupancy interact; it does not guarantee improved latency.

## Data and reproducibility

- Baseline: supplied benchmark.csv.
- Pageable/Pinned: supplied benchmark_memory.csv; fixed-size Nsight Systems H2D/D2H summaries provided in the conversation.
- Three-run kernel comparison: supplied benchmark_kernels.csv, benchmark_kernels_run2.csv, and benchmark_kernels_run3.csv.
- Separable pass timing: supplied separable_nsys.txt.
- Hardware counters: original naive.ncu-repz, tiled.ncu-repz, and separable.ncu-repz. The report files contain Zstandard-compressed version-7 NVR data. Named scalar counters were extracted by decoding report blocks and their metric-name string tables; the grid/block dimensions, shared-memory allocation and DRAM byte-rate identity were cross-checked. Original reports remain the authoritative source. The included ncu_metrics_extracted.csv is a scalar extraction, not an official ncu CSV export. On PACE-ICE, an official CSV can be exported without rerunning profiling:

      ncu --import results/ncu/naive.ncu-repz --page raw --csv > results/ncu/naive.csv

- For use with the project README, copy the relevant figures and results section, and add the actual OS/compiler versions and build commands from the environment. Keep the original uninstrumented benchmark data.

## References

- [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
- [NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- [NVIDIA Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)
- [NVIDIA Nsight Compute Report File Format](https://docs.nvidia.com/nsight-compute/CustomizationGuide/index.html)
- [NVIDIA Nsight Systems Analysis Guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)
