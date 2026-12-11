#!/usr/bin/env bash
# NF output-size check (NF-L2, 2026-11-29). Usage: nf_size_check.sh OUT_DIR CAP_BYTES
# exit 0  measured and <= cap
# exit 17 measured and > cap (outputs kept, nothing removed)
# exit 18 measurement failed: du nonzero, empty or non-numeric value, or a bad cap argument (outputs kept)
# Prints one record line "[nf] size_check du_rc=<rc> bytes=<value> cap=<cap> rc=<exit>" in every case.
set -u
OUT=${1:-}
CAP=${2:-}
finish() { echo "[nf] size_check du_rc=${DU_RC:-NA} bytes=${BYTES:-NA} cap=${CAP:-NA} rc=$1"; exit "$1"; }
if [ -z "$OUT" ] || ! [[ "$CAP" =~ ^[0-9]+$ ]]; then echo "[nf] size_check: bad arguments (out='$OUT' cap='$CAP')"; finish 18; fi
DU_OUT=$(du -sb -- "$OUT")
DU_RC=$?
BYTES=$(printf '%s' "$DU_OUT" | cut -f1)
if [ "$DU_RC" -ne 0 ]; then echo "[nf] output size measurement failed: du rc=$DU_RC (outputs kept, not removed)"; finish 18; fi
if ! [[ "$BYTES" =~ ^[0-9]+$ ]]; then echo "[nf] output size measurement failed: value '$BYTES' is not a non-negative integer (outputs kept, not removed)"; finish 18; fi
if [ "$BYTES" -gt "$CAP" ]; then echo "[nf] output cap exceeded (kept, not removed)"; finish 17; fi
finish 0
