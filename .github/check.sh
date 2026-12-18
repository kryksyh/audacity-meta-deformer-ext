#!/usr/bin/env bash
# Surface native compiler, linker and test errors in the GitHub check summary.
set -euo pipefail
log="$RUNNER_TEMP/deformer-check.log"
if ! "$@" 2>&1 | tee "$log"; then
    diagnostics=$(grep -im 8 -E 'error|exception|failed|unresolved external' "$log" || tail -n 8 "$log")
    diagnostics=${diagnostics//%/%25}
    diagnostics=${diagnostics//$'\r'/}
    echo "::error::${diagnostics//$'\n'/%0A}"
    exit 1
fi
