#!/usr/bin/env python3
"""Extract the named scalar counters used by this project's plots.

Reads the three original Nsight Compute reports (NVR version 7) and uses
the supplied metric-name/scale mapping. This is a report-specific scalar
decoder, not a replacement for NVIDIA's official ncu CSV export. It checks
the expected kernel names, grid/block, shared-memory allocation and DRAM
byte-rate consistency before writing any derived CSV.

Run from the project root:
    python GPU_Performance_Analysis/extract_ncu_metrics.py
"""
import argparse
import csv
import math
import struct
from pathlib import Path

KERNELS = (
    "blurNaiveKernel", "blurTiledKernel",
    "blurHorizontalKernel", "blurVerticalKernel",
)


def varint(data, offset):
    value = 0
    shift = 0
    while offset < len(data) and shift <= 63:
        byte = data[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
        shift += 7
    raise ValueError("Invalid Protocol Buffer varint")


def fields(data):
    i = 0
    while i < len(data):
        key, i = varint(data, i)
        tag, wire_type = key >> 3, key & 7
        if not tag:
            raise ValueError("Invalid field tag")
        if wire_type == 0:
            value, i = varint(data, i)
        elif wire_type in (1, 5):
            n = {1: 8, 5: 4}[wire_type]
            value = data[i:i + n]
            i += n
        elif wire_type == 2:
            n, i = varint(data, i)
            value = data[i:i + n]
            i += n
        else:
            raise ValueError(f"Unsupported wire type {wire_type}")
        if i > len(data):
            raise ValueError("Truncated report field")
        yield tag, wire_type, value


def read_report(path):
    if path.suffix == ".ncu-repz":
        import zstandard
        with path.open("rb") as f:
            with zstandard.ZstdDecompressor().stream_reader(f) as reader:
                return reader.read()
    return path.read_bytes()


def blocks(data):
    if data[:4] != b"NVR\0":
        raise ValueError("Not an NVR report")
    header_size = struct.unpack_from("<I", data, 4)[0]
    i = 8 + header_size
    version = next(v for tag, w, v in fields(data[8:i]) if tag == 1 and w == 0)
    if version != 7:
        raise ValueError(f"Expected NVR version 7, found {version}")
    while i < len(data):
        hlen = struct.unpack_from("<I", data, i)[0]
        header = list(fields(data[i + 4:i + 4 + hlen]))
        payload_size = next(v for tag, w, v in header if tag == 5 and w == 0)
        i += 4 + hlen
        end = i + payload_size
        if end > len(data):
            raise ValueError("Truncated report block")
        records = []
        while i < end:
            n = struct.unpack_from("<I", data, i)[0]
            records.append(data[i + 4:i + 4 + n])
            i += 4 + n
        if i != end:
            raise ValueError("Invalid block size")
        yield header, records


def scalar(data):
    items = list(fields(data))
    if len(items) != 1:
        return None
    tag, wire_type, value = items[0]
    if tag == 3 and wire_type == 1:
        return struct.unpack("<d", value)[0]
    if tag == 5 and wire_type == 0:
        return value
    return None


def extract(report_path):
    strings = []
    for header, records in blocks(read_report(report_path)):
        string_table = next((v for tag, w, v in header if tag == 4 and w == 2), b"")
        strings.extend(v.decode("utf-8") for tag, w, v in fields(string_table)
                       if tag == 1 and w == 2)
        if not any(tag == 2 and w == 0 and v == 1 for tag, w, v in header):
            continue
        if len(records) != 1:
            raise ValueError("Expected a single kernel result in each profiled block")
        result = list(fields(records[0]))
        name = next(v.decode("utf-8") for tag, w, v in result if tag == 6 and w == 2)
        metrics = {}
        for tag, w, message in result:
            if tag != 13 or w != 2:
                continue
            metric_fields = list(fields(message))
            idx = next((v for tag, w, v in metric_fields if tag == 1 and w == 0), None)
            raw = next((v for tag, w, v in metric_fields if tag == 2 and w == 2), None)
            if idx is None or raw is None:
                continue
            value = scalar(raw)
            if value is not None and math.isfinite(value):
                metric_name = strings[idx]
                if metric_name in metrics:
                    raise ValueError(f"Duplicate metric: {metric_name}")
                metrics[metric_name] = value
        if name not in KERNELS:
            raise ValueError(f"Unexpected kernel: {name}")
        if metrics["launch__grid_size"] != 16384 or metrics["launch__block_size"] != 256:
            raise ValueError("Unexpected launch geometry")
        if metrics["launch__shared_mem_per_block_static"] != (1600 if name == "blurTiledKernel" else 0):
            raise ValueError("Unexpected static shared memory allocation")
        rate = (metrics["dram__bytes_read.sum"] + metrics["dram__bytes_write.sum"]) / (
            metrics["gpu__time_duration.sum"] * 1e-9
        )
        if not math.isclose(rate, metrics["dram__bytes.sum.per_second"], rel_tol=1e-6):
            raise ValueError("DRAM byte-rate consistency check failed")
        yield name, metrics


def main():
    analysis_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ncu-dir", type=Path, default=analysis_dir.parent / "results" / "ncu")
    parser.add_argument("--output-dir", type=Path, default=analysis_dir)
    args = parser.parse_args()
    all_metrics = {}
    for stem in ("naive", "tiled", "separable"):
        report = args.ncu_dir / f"{stem}.ncu-repz"
        if not report.exists():
            report = args.ncu_dir / f"{stem}.ncu-rep"
        for kernel, metrics in extract(report):
            if kernel in all_metrics:
                raise ValueError(f"Unexpected multiple results for {kernel}")
            all_metrics[kernel] = metrics
    if set(all_metrics) != set(KERNELS):
        raise ValueError("Missing a required kernel result")
    with (analysis_dir / "ncu_metric_mapping.csv").open(newline="") as f:
        mapping = list(csv.DictReader(f))
    summary = []
    for kernel in KERNELS:
        values = [all_metrics[kernel][row["original_metric_name"]] * float(row["scale_multiplier"])
                  for row in mapping]
        summary.append([kernel, *values])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "ncu_metrics_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kernel", *(row["summary_column"] for row in mapping)])
        for kernel, *values in summary:
            writer.writerow([kernel, *(f"{value:.10g}" for value in values)])
    with (args.output_dir / "ncu_metrics_extracted.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kernel", "metric_name", "scalar_value_from_report"])
        for kernel in KERNELS:
            for name, value in sorted(all_metrics[kernel].items()):
                writer.writerow([kernel, name, value])
    print("Extracted and validated four kernel profiles.")


if __name__ == "__main__":
    main()
