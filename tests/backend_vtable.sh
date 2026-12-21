#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc -Ic -I"$(lean --print-prefix)/include" -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
    -ffunction-sections -fdata-sections -Wl,--gc-sections \
    tests/backend_vtable.c -pthread -lm -ldl -o "$tmp/backend_vtable"
"$tmp/backend_vtable"
