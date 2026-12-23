#!/usr/bin/env bash
# The expert kernels of prompt chunks against the usual one. Needs a CUDA GPU with 1 GB free and the headers of cuda/embed.py.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d ./build-cuda-experts.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
"${CC:-cc}" -std=gnu11 -O2 -Wall -Wextra -Werror -I.lake/build/cuda tests/cuda_experts.c -ldl -lm -o "$tmp/test"
"$tmp/test"
