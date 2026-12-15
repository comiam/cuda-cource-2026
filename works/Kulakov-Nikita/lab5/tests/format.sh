#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! clang-format --version | grep -q '18\.1\.8'; then
  echo 'Required clang-format version: 18.1.8' >&2
  exit 1
fi
style='{BasedOnStyle: Google, Language: Cpp, Standard: c++17}'
find src include tests -type f \( -name '*.cu' -o -name '*.cpp' -o -name '*.h' \) \
  -exec clang-format --style="$style" -i {} +
find src include tests -type f \( -name '*.cu' -o -name '*.cpp' -o -name '*.h' \) \
  -exec clang-format --style="$style" --dry-run --Werror {} +
if [[ -f ../../../.ruff.toml ]]; then
  ruff format --config ../../../.ruff.toml tests/
  ruff check --config ../../../.ruff.toml tests/
else
  ruff format --line-length 100 tests/
  ruff check tests/
fi
if [[ -f ../../../.cmake-format.yaml ]]; then
  cmake-format -c ../../../.cmake-format.yaml -i CMakeLists.txt
else
  cmake-format --line-width 100 -i CMakeLists.txt
fi
