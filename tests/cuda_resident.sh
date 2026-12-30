#!/usr/bin/env bash
# Host logic of the resident engine under ASan and UBSan, then its threads under TSan. Needs the PTX headers of cuda/embed.py, no GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d ./build-cuda-resident.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
asan() {
    "${CC:-cc}" -std=gnu11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Werror \
        -I.lake/build/cuda tests/cuda_resident.c -ldl -pthread -o "$tmp/test" && (cd "$tmp" && ASAN_OPTIONS=detect_leaks=0 ./test)
}
asan & pid=$!
"${CC:-cc}" -std=gnu11 -O1 -g -fsanitize=thread -Wall -Wextra -Werror -I.lake/build/cuda tests/cuda_resident.c -ldl -pthread -o "$tmp/tsan"
(cd "$tmp" && setarch "$(uname -m)" -R ./tsan) # TSan cannot map its shadow under wide address randomization
wait "$pid"
