#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
build="$(realpath "${BUILD_DIR:-build}")"
data="$(realpath "${1:-data/cifar-100-binary}")"
epochs="${EPOCHS:-30}"
batch="${BATCH:-32}"
lr="${LR:-0.003}"
mkdir -p results
test -f "$data/train.bin"
test -f "$data/test.bin"
{
  nvidia-smi
  nvcc --version
  python3 -c 'import torch; print("PyTorch", torch.__version__, "cuDNN", torch.backends.cudnn.version())'
} > results/environment.txt
python3 tests/check.py --build "$build" 2>&1 | tee results/check.log
"$build/model_check" --bench | tee results/bench.csv
"$build/model_check" --affine-bench | tee results/affine.csv
# Keep large artifacts outside Git.
"$build/submission" --mode train --input "$data/train.bin" \
  --output "$data/model.ckpt" --epochs "$epochs" --batch "$batch" --lr "$lr" --profile \
  | tee results/train.log
"$build/submission" --mode eval --input "$data/test.bin" \
  --output "$data/predictions.txt" --batch "$batch" | tee results/eval.log
python3 tests/train_reference.py --train "$data/train.bin" --test "$data/test.bin" \
  --epochs "$epochs" --batch "$batch" --lr "$lr" | tee results/reference.log
if command -v nsys >/dev/null; then
  # Use a separate output and a short representative full-network training run.
  profile_dir="$(mktemp -d)"
  head -c $((3074 * 256)) "$data/train.bin" > "$profile_dir/train.bin"
  nsys profile --trace=cuda,cublas,cudnn --force-overwrite=true \
    -o results/profile "$build/submission" --mode train \
    --input "$profile_dir/train.bin" --output "$profile_dir/model.ckpt" \
    --epochs 2 --batch "$batch" --profile | tee results/profile.log
  nsys stats --report cuda_gpu_kern_sum,cuda_api_sum results/profile.nsys-rep \
    > results/nsys.txt
  rm -rf "$profile_dir"
fi
python3 tests/report.py
