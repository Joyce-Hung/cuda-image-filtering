#!/bin/bash
set -e
module load cuda
nvcc --version

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
