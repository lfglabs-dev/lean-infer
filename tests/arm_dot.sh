#!/usr/bin/env bash
# Linux ARM64 with ASIMDDP. Usage: bash tests/arm_dot.sh [--bench]
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d ./build-arm-dot.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
compiler=${CC:-cc}
build() {
    "$compiler" "$@" -Wall -Wextra -Werror -I"$(lean --print-prefix)/include" \
        -ffunction-sections -fdata-sections -Wl,--gc-sections tests/arm_dot.c \
        -pthread -lm -ldl -o "$tmp/test"
}
# The kernels must agree whether or not the compiler may fuse floating-point operations.
build -O3 -ffp-contract=off
"$tmp/test"
build -O3
"$tmp/test" "$@"
