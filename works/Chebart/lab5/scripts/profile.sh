#!/usr/bin/env bash
set -euo pipefail

build=${1:-build}
input=${2:-build/data/profile.bin}
trials=${3:-5}
learning_rate=0.1

if [[ ! "$trials" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Expected a positive number of trials\n' >&2
    exit 2
fi

output="$build/profiles"
mkdir -p "$output"

for ((trial = 1; trial <= trials; ++trial)); do
    cases=(gpu-32 cpu-32 gpu-128)
    if ((trial % 2 == 0)); then
        cases=(gpu-128 cpu-32 gpu-32)
    fi

    for case in "${cases[@]}"; do
        target=submission
        if [[ "$case" == cpu-32 ]]; then
            target=submission_baseline
        fi

        args=(
            --mode train --input "$input" --output "$output/$trial-$case.ckpt"
            --epochs 5 --learning-rate "$learning_rate"
            --micro-batch-size "${case##*-}" --profile-steps 32
        )
        "$build/$target" "${args[@]}" | tee "$output/$trial-$case.log"
    done

    cmp "$output/$trial-cpu-32.ckpt" "$output/$trial-gpu-32.ckpt"
done

if command -v nsys >/dev/null; then
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
        --cuda-event-trace=false --force-overwrite=true \
        --output="$output/gpu-128" "$build/submission" --mode train \
        --input "$input" --output "$output/nsys.ckpt" --epochs 2 \
        --learning-rate "$learning_rate" --micro-batch-size 128
    nsys stats --force-export=true \
        --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,nvtx_pushpop_sum \
        "$output/gpu-128.nsys-rep" > "$output/gpu-128.txt"
fi
