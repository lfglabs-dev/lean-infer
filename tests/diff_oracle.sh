#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc -Ic -O2 -Wall -Wextra -Werror -fsanitize=address,undefined tests/diff_oracle.c -lm -o "$tmp/diff_oracle"
"$tmp/diff_oracle"
