#!/usr/bin/env bash
# Linux. Stress the host worker pool, plain and under ThreadSanitizer.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d ./build-par-pool.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
compiler=${CC:-cc}
include=${LEAN_INCLUDE:-$(lean --print-prefix)/include}
for mode in "-O3" "-O1 -g -fsanitize=thread"; do
    # shellcheck disable=SC2086
    "$compiler" $mode -Wall -Wextra -Werror -I"$include" -ffunction-sections -fdata-sections \
        -Wl,--gc-sections tests/par_pool.c -pthread -lm -ldl -o "$tmp/test"
    # A lost wake-up hangs, so bound the time. TSan needs a fixed address layout on some kernels.
    timeout 100 setarch -R "$tmp/test"
done
