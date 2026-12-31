#!/usr/bin/env bash
# Steering strength of parallel Mistral 5 chats: host logic under ASan and UBSan. Needs the PTX headers of cuda/embed.py, no GPU.
# `gpu` as first argument also runs the write kernel on a GB10 (some 40 MB of memory, no model).
set -euo pipefail
cd "$(dirname "$0")/.."
# A sum of floats that several blocks add to depends on which comes first, and then the same request can get another answer
if grep -nE '(atom|red)\.[a-z.]*add[a-z0-9.]*\.(f|bf)[0-9]|__nvvm_atom_[a-z_]*add[a-z_]*_[fd]\b|atomic(Add|Sub)|__(sync|atomic)_[a-z_]*(add|sub)' cuda/mistral5_cuda.cu; then echo "floats added atomically in cuda/mistral5_cuda.cu" >&2; exit 1; fi
tmp=$(mktemp -d ./build-cuda-mistral5.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
flags=(-std=gnu2x -g -Wall -Wextra -Werror -I.lake/build/cuda tests/cuda_mistral5.c -ldl -lm -pthread)
"${CC:-cc}" -O1 -fsanitize=address,undefined -fno-sanitize-recover=all "${flags[@]}" -o "$tmp/test"
ASAN_OPTIONS=detect_leaks=0 "$tmp/test"
if [ "${1:-}" = gpu ]; then
    "${CC:-cc}" -O2 "${flags[@]}" -o "$tmp/gpu"
    "$tmp/gpu" gpu
fi
