#!/usr/bin/env bash
# Steering strength of parallel Mistral 5 chats: host logic under ASan and UBSan. Needs the PTX headers of cuda/embed.py, no GPU.
# `gpu` as first argument also runs the write kernel on a GB10 (a few MB of memory, no model).
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d ./build-cuda-mistral5.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
flags=(-std=gnu11 -g -Wall -Wextra -Werror -I.lake/build/cuda tests/cuda_mistral5.c -ldl -lm -pthread)
"${CC:-cc}" -O1 -fsanitize=address,undefined -fno-sanitize-recover=all "${flags[@]}" -o "$tmp/test"
ASAN_OPTIONS=detect_leaks=0 "$tmp/test"
if [ "${1:-}" = gpu ]; then
    "${CC:-cc}" -O2 "${flags[@]}" -o "$tmp/gpu"
    "$tmp/gpu" gpu
fi
