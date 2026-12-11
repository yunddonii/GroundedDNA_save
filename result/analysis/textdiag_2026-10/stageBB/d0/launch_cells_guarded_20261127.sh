#!/usr/bin/env bash
set -u
[ "$#" -eq 1 ] || exit 2
D0ROOT=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/d0
D0CHECK=$D0ROOT/pins_logs/cells_20261127
mkdir "$D0CHECK" || exit 20
(cd "$D0ROOT" && sha256sum -c PINS_BB_VB2D0_v3.txt) > "$D0CHECK/pre_PIN.log" 2>&1 || exit 21
sha256sum -c "$D0ROOT/RECOVERY_INPUTS_VB2D0.txt" > "$D0CHECK/pre_INPUTS.log" 2>&1 || exit 22
bash "$D0ROOT/run_vb2d0_v3.sh" cells VB2D0 "$1"
D0_RUN_RC=$?
(cd "$D0ROOT" && sha256sum -c PINS_BB_VB2D0_v3.txt) > "$D0CHECK/post_PIN.log" 2>&1
D0_PIN_RC=$?
sha256sum -c "$D0ROOT/RECOVERY_INPUTS_VB2D0.txt" > "$D0CHECK/post_INPUTS.log" 2>&1
D0_INPUT_RC=$?
printf 'runner_rc=%s\npost_pin_rc=%s\npost_inputs_rc=%s\n' "$D0_RUN_RC" "$D0_PIN_RC" "$D0_INPUT_RC" > "$D0CHECK/status.txt"
[ "$D0_RUN_RC" -eq 0 ] && [ "$D0_PIN_RC" -eq 0 ] && [ "$D0_INPUT_RC" -eq 0 ]
