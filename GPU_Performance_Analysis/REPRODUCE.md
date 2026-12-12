# Reproduce the analysis figures

Place the entire GPU_Performance_Analysis folder next to the original results
folder in the project root. The original benchmark CSV files and saved NCU
reports are the experimental evidence. The analysis CSVs are derived values.

Install the Python plotting dependencies in an environment of your choice:

    python -m pip install numpy pandas matplotlib

Generate the four PNG figures with the plotting source:

    python GPU_Performance_Analysis/generate_figures.py

No GPU or profiler rerun is required. The script reads the original benchmark
CSV files and the included transfer/profile metric summaries. It recomputes the
three-run benchmark statistics and the estimated transfer bandwidth directly
from those recorded values. To write to a separate directory instead:

    python GPU_Performance_Analysis/generate_figures.py --output-dir demo/analysis

Optional: reconstruct the extracted Nsight Compute scalar data directly from
the three original version-7 reports:

    python -m pip install zstandard
    python GPU_Performance_Analysis/extract_ncu_metrics.py

This helper reads the original compressed reports without running CUDA.
It is specific to the recorded report format and kernel configuration.
NVIDIA's ncu import/export remains the authoritative way to view the original
profiling reports. The existing summaries are sufficient for regenerating the
figures.

The H2D image-only bandwidth estimate is documented in transfer_summary.csv
and Performance_Analysis.md: the smallest H2D event is assumed to be the
100-byte Gaussian-weight copy.
