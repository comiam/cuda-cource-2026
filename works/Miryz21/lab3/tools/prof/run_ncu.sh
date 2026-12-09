#!/usr/bin/env bash
# Профилирование ядер Lab 3 через ncu (Nsight Compute). Требует root:
# счётчики разрешены только администраторам (RmProfilingAdminOnly=1).
#
#   sudo bash tools/prof/run_ncu.sh [входной.png]        # по умолчанию coffee 4096²
#
# Нужен ncu 12.8+ — в CUDA 12.4 CUPTI не поддерживает sm_120 (RTX 50xx).
# Ставится из дистрибутива: sudo apt install nsight-compute-2025.4.1
# (лежит в /opt/nvidia/nsight-compute/<версия>/ncu — скрипт берёт самый
# свежий сам; старый ncu из PATH (CUDA 12.4) на sm_120 падает).
#
# На каждом режиме профилируется один замерный запуск ядра (прогрев пропущен),
# полный набор метрик (set full): длительность, DRAM/L2, обращения global и
# shared, ста́ллы (barrier), occupancy, интенсивность. Экспорт — .ncu-rep
# (открывать в GUI) и .csv (raw-страница, все метрики) в results/ncu/.
set -euo pipefail
cd "$(dirname "$0")/../.."

IMG="${1:-data/photo_4096x4096.png}"
OUT=results/ncu
mkdir -p "$OUT"

if [[ "$(id -u)" != 0 ]]; then
  echo "нужен root (профиль только администраторам): sudo bash tools/prof/run_ncu.sh"
  exit 1
fi
# Самый свежий ncu из /opt/nvidia/nsight-compute/*/ncu (2025.4.1+ умеет
# sm_120); старый из PATH (CUDA 12.4) — только как последний вариант.
NCU="$(ls -d /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | sort -V | tail -1)"
if [[ -z "$NCU" ]]; then
  NCU="$(command -v ncu || true)"
fi
if [[ -z "$NCU" ]]; then
  echo "ncu не найден. Нужен Nsight Compute 12.8+ (sm_120):"
  echo "  sudo apt install nsight-compute-2025.4.1"
  exit 1
fi
echo "ncu: $NCU"
"$NCU" --version | head -2
ulimit -l unlimited 2>/dev/null || true   # CUPTI требует unlimited memlock
if [[ ! -x build/submission ]]; then
  echo "нет build/submission — сначала: cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --target submission"
  exit 1
fi

for mode in global global2 shared shared2; do
  echo "=== $mode ==="
  "$NCU" --set full \
      --kernel-name "regex:Sobel" \
      --launch-skip 1 --launch-count 1 \
      --export "$OUT/$mode" --force-overwrite \
      ./build/submission --input "$IMG" --output "$OUT/out_$mode.png" \
          --mode "$mode" --repeat 1 --warmup 1
  "$NCU" --import "$OUT/$mode.ncu-rep" --csv --page raw > "$OUT/$mode.csv"
done

echo "готово: $OUT/<mode>.ncu-rep (GUI) и $OUT/<mode>.csv (метрики)"
