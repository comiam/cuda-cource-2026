#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python3 -c 'import numpy, scipy, PIL'
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target submission lab3_bench -j 4

{
  nvidia-smi --query-gpu=name,driver_version --format=csv
  nvcc --version
  c++ --version
  cmake --version
  python3 --version
  python3 -c 'import numpy, scipy, PIL; print(numpy.__version__, scipy.__version__, PIL.__version__)'
} | tee build/environment.txt

python3 -u tests/check.py | tee build/check.md
./build/submission --input data/astronaut.png --output build/edges-shared.png --mode shared
./build/lab3_bench | tee build/bench.md

ncu_bin=${NCU:-ncu}
if ! command -v "$ncu_bin" >/dev/null; then
  printf '%s\n' 'Nsight Compute missing. Set NCU to the path to ncu and run again.' >&2
  exit 1
fi
"$ncu_bin" --version | tee -a build/environment.txt
for mode in global global-sliding shared-linear shared-rows; do
  "$ncu_bin" --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --section WarpStateStats --section SchedulerStats --section SourceCounters \
    --import-source yes --force-overwrite --export "build/profile-$mode" \
    ./build/lab3_bench --profile "$mode"
  report="build/profile-$mode.ncu-rep"
  compressed="${report}z"
  if [[ -f "$compressed" && ( ! -f "$report" || "$compressed" -nt "$report" ) ]]; then
    report="$compressed"
  fi
  "$ncu_bin" --import "$report" --page details \
    | tee "build/profile-$mode.txt"
done
