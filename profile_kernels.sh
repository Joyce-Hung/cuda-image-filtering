#!/bin/bash
set -e

mkdir -p results/ncu

sections=(
    --section SpeedOfLight
    --section MemoryWorkloadAnalysis
    --section MemoryWorkloadAnalysis_Tables
    --section LaunchStats
    --section Occupancy
    --section WarpStateStats
)

# Naive
ncu "${sections[@]}" \
    --kernel-name regex:blurNaiveKernel \
    --launch-skip 3 --launch-count 1 \
    -o results/ncu/naive \
    ./build/final_project --profile-kernel Naive

# Tiled
ncu "${sections[@]}" \
    --kernel-name regex:blurTiledKernel \
    --launch-skip 3 --launch-count 1 \
    -o results/ncu/tiled \
    ./build/final_project --profile-kernel Tiled

# Separable
ncu "${sections[@]}" \
    --kernel-name 'regex:blur(Horizontal|Vertical)Kernel' \
    --launch-skip 6 --launch-count 2 \
    -o results/ncu/separable \
    ./build/final_project --profile-kernel Separable