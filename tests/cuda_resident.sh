#!/usr/bin/env bash
# Host logic of the resident engine under ASan and UBSan. Needs the PTX headers of cuda/embed.py, no GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d ./build-cuda-resident.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
"${CC:-cc}" -std=gnu11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Werror \
    -I.lake/build/cuda tests/cuda_resident.c -ldl -o "$tmp/test"
(cd "$tmp" && ASAN_OPTIONS=detect_leaks=0 ./test)
