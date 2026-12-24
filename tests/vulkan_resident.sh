#!/usr/bin/env bash
# Host logic of the resident Vulkan engine under ASan and UBSan. Needs the header of vulkan/embed.py and the Vulkan headers, no GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d ./build-vulkan-resident.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
"${CC:-cc}" -std=gnu11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Werror \
    -I.lake/build/vulkan ${VULKAN_INCLUDE:+-isystem "$VULKAN_INCLUDE"} tests/vulkan_resident.c -ldl -lm -lpthread -o "$tmp/test"
(cd "$tmp" && ./test)
