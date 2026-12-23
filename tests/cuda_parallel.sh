#!/usr/bin/env bash
# The state kernels of parallel chats against the single-chat ones. Needs a CUDA GPU with 1 GB free and the headers of cuda/embed.py.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d ./build-cuda-parallel.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
"${CC:-cc}" -std=gnu11 -O2 -Wall -Wextra -Werror -I.lake/build/cuda tests/cuda_parallel.c -ldl -lm -o "$tmp/test"
"$tmp/test"
