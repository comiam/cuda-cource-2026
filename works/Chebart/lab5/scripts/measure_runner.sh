#!/usr/bin/env bash
set -euo pipefail

# Пример: bash scripts/measure_runner.sh build/submission --input ... --output ...
cpu=$(awk '/^Cpus_allowed_list:/{split($2, ranges, /[-,]/); print ranges[1]}' /proc/self/status)
gpu=${LAB5_GPU_INDEX:-0}

device_memory() {
    nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits
}

baseline=$(device_memory)
device_peak=$baseline
process_peak=0
rss_peak=0
start=$(date +%s%N)

taskset -c "$cpu" timeout 60s "$@" &
wrapper=$!

while kill -0 "$wrapper" 2>/dev/null; do
    pid=
    read -r pid _ 2>/dev/null < "/proc/$wrapper/task/$wrapper/children" || true
    if [[ -n "$pid" ]]; then
        rss=$(awk '/^VmHWM:/{print $2}' "/proc/$pid/status" 2>/dev/null || true)
        if [[ -n "$rss" && "$rss" -gt "$rss_peak" ]]; then
            rss_peak=$rss
        fi
    fi

    peak=$(device_memory)
    if (( peak > device_peak )); then
        device_peak=$peak
    fi
    if [[ -n "$pid" ]]; then
        used=$(nvidia-smi -i "$gpu" --query-compute-apps=pid,used_gpu_memory \
            --format=csv,noheader,nounits | awk -F, -v pid="$pid" '$1 == pid {print $2 + 0}')
        if [[ -n "$used" && "$used" -gt "$process_peak" ]]; then
            process_peak=$used
        fi
    fi
    sleep 0.05
done

status=0
wait "$wrapper" || status=$?
stop=$(date +%s%N)
printf 'exit=%d cpu=%s wall_ms=%d peak_rss_kib=%d device_delta_mib=%d process_peak_mib=%s\n' \
    "$status" "$cpu" "$(((stop - start) / 1000000))" "$rss_peak" \
    "$((device_peak - baseline))" "${process_peak/#0/N\/A}"
exit "$status"
