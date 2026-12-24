#!/usr/bin/env bash
# The two-stage output head against the full product on a Vulkan device. Usage: tests/vulkan_head.sh DRIVER, a loader or driver library.
# Needs the header of vulkan/embed.py, the Vulkan headers and about 700 MB. RUN, if set, is put before the program.
set -euo pipefail
driver=${1:?usage: tests/vulkan_head.sh DRIVER}
cd "$(dirname "$0")/.."
tmp=$(mktemp -d ./build-vulkan-head.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
"${CC:-cc}" -std=gnu11 -O2 -Wall -Wextra -Werror \
    -I.lake/build/vulkan ${VULKAN_INCLUDE:+-isystem "$VULKAN_INCLUDE"} tests/vulkan_head.c -ldl -lm -lpthread -o "$tmp/test"
${RUN:-} "$tmp/test" "$driver"
