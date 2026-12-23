#!/usr/bin/env bash
# The two-stage output head against the full product. Needs a CUDA GPU with 2 GB free and the headers of cuda/embed.py.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d ./build-cuda-head.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
"${CC:-cc}" -std=gnu11 -O2 -Wall -Wextra -Werror -I.lake/build/cuda tests/cuda_head.c -ldl -lm -o "$tmp/test"
"$tmp/test"
