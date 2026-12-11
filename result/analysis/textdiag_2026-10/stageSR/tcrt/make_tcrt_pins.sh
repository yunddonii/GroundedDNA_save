#!/usr/bin/env bash
# Writes PINS_TCRT.txt (sha256sum format) once. Contents:
#   sources: every .py of stageBB/PINS_BB_VTB2.txt (the traced trainer / entry / compact_save / scorer set of the last training on this
#            tree, 193 lines incl. the four supervisor-added lazy imports) except the gdna_bb_dev tool files, re-hashed now;
#            + stageWD/fidelity_harness.py (the smoke harness)
#   data:    the 3 frozen 10-22 base commands, the 3 10-28 TC commands, the 3 10-22 reference args.txt, the COCO cache files the commands
#            read except the three 6 GB visual_tokens*.f16.npy arrays (as in the earlier training pins), the pretrained CLIP snapshot
#            (config.json, pytorch_model.bin, revision 57c21647)
#   own:     gen_tcrt.py, check_tcrt.py, tau_evidence.py, parse_pair.py, run_tcrt.sh, make_tcrt_pins.sh, run_tcrt_mutants.py,
#            tests/test_tcrt.py, tests/test_tau_evidence.py, tests/fake_runner_check.sh, cmds/*.cmd (7), static/parsed_args.json
# v2 (2026-11-27): OWN adds smoke_gate.py, tests/test_smoke_gate.py and PINS_TCRT_v1_a76048e7.txt (v1 builder kept in v1_preserved/).
# Refuses to overwrite; any hashing failure leaves no PINS_TCRT.txt (tmp -> rename only on success).
set -euo pipefail
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrt; TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
P=$T/PINS_TCRT.txt; [ ! -e $P ] || { echo "$P exists"; exit 1; }
C=/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f; HF=/home/yschoi/.cache/huggingface/hub/models--openai--clip-vit-base-patch16/snapshots/57c216476eefef5ab752ec549e440a49ae4ae5f3
R=/home/yschoi/GroundedDNA/result; SUF=+bs+64+e+60+proj_lr+0.001
mapfile -t SRC < <(awk '{print $2}' $TD/stageBB/PINS_BB_VTB2.txt | grep -E '\.py$' | grep -v '/gdna_bb_dev/')
[ ${#SRC[@]} -ge 70 ] || { echo "source list too short: ${#SRC[@]}"; exit 1; }
DATA=()
for s in 42 43 44; do
  DATA+=($TD/stageV6/cmds_c1f/td1_coco_V6c1fK64apG0PS_N44_s$s.cmd $TD/stageV6/cmds_sntc/td1_coco_V6c1fK64apG0PSTC_N44_s$s.cmd
         "$R/261022+mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44_s$s$SUF/args.txt")
done
for f in $(ls $C | grep -v -E '^visual_tokens(_aug[01])?\.f16\.npy$'); do DATA+=($C/$f); done
DATA+=($HF/config.json $HF/pytorch_model.bin)
OWN=($T/gen_tcrt.py $T/check_tcrt.py $T/tau_evidence.py $T/parse_pair.py $T/run_tcrt.sh $T/make_tcrt_pins.sh $T/run_tcrt_mutants.py
     $T/tests/test_tcrt.py $T/tests/test_tau_evidence.py $T/tests/fake_runner_check.sh $T/static/parsed_args.json $T/cmds/*.cmd
     $T/smoke_gate.py $T/tests/test_smoke_gate.py $T/PINS_TCRT_v1_a76048e7.txt)   # (v2) + smoke gate, its tests, the v1 PIN list
sha256sum "${SRC[@]}" $TD/stageWD/fidelity_harness.py "${DATA[@]}" "${OWN[@]}" > $P.tmp
mv $P.tmp $P
echo "$P: $(wc -l < $P) entries (${#SRC[@]} + 1 sources, ${#DATA[@]} data, ${#OWN[@]} own)"; ( cd $T && sha256sum -c --quiet PINS_TCRT.txt ) && echo PINS_OK
sha256sum $P
