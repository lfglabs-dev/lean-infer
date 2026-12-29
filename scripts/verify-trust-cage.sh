#!/usr/bin/env bash
# Trust-cage verification gate (adopting aurora-silicon/vane practices):
# 1. linfer lint (TRUSTED.md line+FNV1a64 lock, 0 sorry, 0 native_decide, Core 0 import Lean)
# 2. Single transitive closure SHA-256 digest over LeanInfer/Spec.lean (spec-pins.sha256)
# 3. Independent leanchecker kernel replay over LeanInfer, LeanInfer.Spec, LeanInferProofs, LeanInferAne
# 4. Cross-backend differential oracle (CPU == CDSP == AMX/I8MM == ANE)
set -euo pipefail
cd "$(dirname "$0")/.."

.lake/build/bin/linfer lint
python3 scripts/spec_closure.py --repo-root . --pins spec-pins.sha256
sha256sum -c spec-pins.sha256 >/dev/null

if command -v leanchecker >/dev/null 2>&1; then
    LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-2}" LEAN_PATH="$(lake env printenv LEAN_PATH)" leanchecker LeanInfer LeanInfer.Spec LeanInferProofs LeanInferAne
    echo "[trust-cage] leanchecker independent kernel replay PASS"
else
    echo "[trust-cage] ERROR: leanchecker not found in PATH" >&2
    exit 1
fi

bash tests/diff_oracle.sh
echo "[trust-cage] ALL TRUST-CAGE GATES PASS"
