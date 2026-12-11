#!/usr/bin/env bash
# NF production entry point (NF-L1, 2026-11-29). The ONLY command for the cleared one-shot run.
# - takes no arguments: the output directory is the canonical out_20261129 and the PIN is the canonical PINS_NF.txt;
# - refuses any NF_* variable (NF_DRY, NF_DRY_FAIL, NF_PINS, NF_TEST_*, NF_SRC, ...) and SR_SRC before anything runs;
# - verifies the sha256 of run_nf.sh and nf_size_check.sh, then runs run_nf.sh under `env -i` with a fixed minimal
#   environment, so no test knob, PYTHONPATH or other inherited variable can reach the run; the names (not values) of the
#   stripped variables are printed for the record. The dry / test paths of run_nf.sh stay usable only on scratch copies.
set -u
HERE=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline/dna_nf
CORE=$HERE/run_nf.sh
CORE_SHA=75ef2bbb153459cace216dac542164898b1b5172b6f896fd15a2403e76f01762
SIZE=$HERE/nf_size_check.sh
SIZE_SHA=8da75c64410b5ee2993fceb5ef9c167e120442f8550f1d515f7b5c3b939b4d2f
KEEP='^(HOME|PATH|LANG|TZ)$'

if [ "$#" -ne 0 ]; then echo "[nf-prod] refuse: no arguments allowed (output and PIN are fixed)"; exit 2; fi
BAD=$(compgen -e | grep -E '^(NF_.*|SR_SRC)$' | tr '\n' ' ')
if [ -n "$BAD" ]; then echo "[nf-prod] refuse: test / redirect variables are set: $BAD"; exit 2; fi
if ! echo "$CORE_SHA  $CORE" | sha256sum -c --quiet - ; then echo "[nf-prod] refuse: run_nf.sh sha mismatch"; exit 2; fi
if ! echo "$SIZE_SHA  $SIZE" | sha256sum -c --quiet - ; then echo "[nf-prod] refuse: nf_size_check.sh sha mismatch"; exit 2; fi
STRIPPED=$(compgen -e | grep -vE "$KEEP" | sort | tr '\n' ' ')
echo "[nf-prod] $(date '+%Y-%m-%d %H:%M:%S %Z') core=$CORE_SHA size=$SIZE_SHA env=-i HOME PATH=/usr/bin:/bin LANG=C.UTF-8 TZ=Asia/Seoul"
echo "[nf-prod] stripped variables (names only): $STRIPPED"
exec env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=C.UTF-8 TZ=Asia/Seoul /bin/bash "$CORE"
