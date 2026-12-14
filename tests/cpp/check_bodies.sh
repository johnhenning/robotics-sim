#!/bin/sh
# Run from the checkout after uv sync with the default lock.
set -eu
site=.venv/lib/python3.14/site-packages
mj=$site/mujoco
mkdir -p reports
case "$(uname)" in
  Darwin) lib="$mj/libmujoco.3.17.0.dylib" ;;
  Linux) lib="$mj/libmujoco.so.3.17.0" ;;
  *) echo "Use Linux or macOS" >&2; exit 1 ;;
esac
"${CXX:-c++}" -std=c++20 -O2 -ffp-contract=off -Iinclude -I"$mj/include" \
  tests/cpp/body_metrics.cpp "$lib" -o reports/test_body_metrics
DYLD_LIBRARY_PATH="$mj" LD_LIBRARY_PATH="$mj" reports/test_body_metrics "$site/gymnasium/envs/mujoco/assets"
