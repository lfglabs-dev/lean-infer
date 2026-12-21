#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc -Ic -O2 -Wall -Wextra -Werror -fsanitize=address,undefined tests/apple_silicon.c -lm -o "$tmp/apple_silicon"
"$tmp/apple_silicon"
