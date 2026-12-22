#!/usr/bin/env bash
# LINFER_ORACLE_CUDA: unset = no CUDA leg, mock = CPU driver double (no GPU),
# gpu = the installed NVIDIA driver and device 0. A requested leg never skips.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
flags=(-Ic -O2 -Wall -Wextra -Werror -fsanitize=address,undefined)
mode=${LINFER_ORACLE_CUDA:-off}
case "$mode" in
    off) ;;
    mock|gpu)
        python3 -B cuda/embed.py "$tmp/ptx"
        flags+=(-DLINFER_ENABLE_CUDA -I"$tmp/ptx" -ffp-contract=off)
        ;;
    *) echo "LINFER_ORACLE_CUDA must be mock or gpu" >&2; exit 2 ;;
esac
cc "${flags[@]}" tests/diff_oracle.c -lm -ldl -o "$tmp/diff_oracle"
if [ "$mode" = mock ]; then
    mkdir "$tmp/mock"
    cc -fPIC -shared -Wl,-soname,libcuda.so.1 -DLINFER_ENABLE_CUDA -I"$tmp/ptx" \
        -ffp-contract=off tests/cuda_driver.c -ldl -o "$tmp/mock/libcuda.so.1"
    LD_LIBRARY_PATH="$tmp/mock" "$tmp/diff_oracle"
elif [ "$mode" = gpu ]; then
    # The driver maps its VA range over the ASan shadow gap and keeps
    # process-lifetime allocations.
    ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=0 "$tmp/diff_oracle"
else
    "$tmp/diff_oracle"
fi
echo "[diff-oracle] cuda=$mode"
