#!/usr/bin/env bash
# Writes PINS_T2CT_<ARM>.txt (sha256sum format) once (2026-11-29, T2CT T2 cells; ARM = CURT2 or CPDT2, one PIN per arm and per run).
# Derived from make_t2ct_curb_pins.sh 2325f665 (v2: the temporary list is content-verified first; only a verified list is issued, by an
# exclusive link; a failed verification exits nonzero with no PINS_OK and no issued PIN). Contents (one line per distinct path):
#   gate-1 identity : PINS_T2CT_GATE1.txt must still verify; then every .py it lists is RE-HASHED here (the trainer / entry / compact_save
#                     closure of the applied tree, the generator chain, the nest-gate helpers)
#   evidence        : out/gate1/GATE1_OK.json, out/gate1/PINS_at_start.txt, the gate-1 tmux .cmd/.log/.status, PINS_T2CT_GATE1.txt, the
#                     POST_APPLY record; [CURT2] PINS_T2CT_CURB.txt must still verify, then out/curb/CURB_OK.json, gnest_gate.json,
#                     gnest_preflight.json, PINS_at_start.txt, PINS_T2CT_CURB.txt and the CUR-B tmux .cmd/.log/.status
#   commands        : cmds/*.cmd (29), the 9 CURRENT seed commands, the 9 TCX BASE (XB) commands and the 3 11-24 CPD s42 commands the
#                     generator check reads
#   bases           : every file manifests/T2_BASE_MANIFEST_<ARM>.json lists (args.txt, log.csv, the P and L checkpoints + runtime
#                     sidecars of the 9 own-seed base runs) and its base record (CURB_OK.json or GREUSE_MANIFEST.json)
#   data            : the COCO / NUS / Flickr v6 cache dirs except the visual_tokens arrays; the CLIP snapshot
#   own             : gen_t2ct.py, check_t2ct_gnest.py, check_t2ct_t2.py, run_t2ct_t2.sh, run_t2ct_curb.sh (its contract lines are
#                     compared by a test), this file, build_t2_base_manifest.py, run_t2_mutants.py + its records, tests/test_t2ct_t2.py,
#                     tests/test_t2ct_t2_pins.py, run_t2_pin_builder_mutants.py + its records, PREREGISTRATION_T2CT.md + AMEND1 + AMEND2,
#                     tmux_local_run.sh, tests/test_tmux_local_run.py, manifests/*.json (5), t2_closure_check.py;
#                     the adopted verification evidence (supervision 25): battery run 1 JSON (77/80) + its tmux records, run_t2_focus3.py +
#                     mutants_t2_focus3_20261130.json + its tmux records, pre_t2_run2/* (the run-1 test file); the cancelled run 2's
#                     CANCELLED record and tmux records are listed when present (never required)
# Not pinned: the dataset split files under /home/yschoi/GroundedDNA/dataset/*/setting1 (hashing test.txt would read the official labels).
# Refuses to overwrite; any missing file or hashing failure leaves no PINS file.
# Usage: make_t2ct_t2_pins.sh CURT2|CPDT2
set -euo pipefail
ARM=${1:-}
case "$ARM" in CURT2|CPDT2) ;; *) echo "usage: make_t2ct_t2_pins.sh CURT2|CPDT2"; exit 2 ;; esac
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
P=$T/PINS_T2CT_$ARM.txt; [ ! -e $P ] || { echo "$P exists"; exit 1; }
PYI=/home/yschoi/.conda/envs/dna_hashing/bin/python
HF=/home/yschoi/.cache/huggingface/hub/models--openai--clip-vit-base-patch16/snapshots/57c216476eefef5ab752ec549e440a49ae4ae5f3
CD=/home/yschoi/gdna_cache_dense
ST=$TD/stageV8/r7_checks/tmux
APPLIED=/home/yschoi/gdna_bb_dev/t2ct_20261129/POST_APPLY_SHA256.txt
MAN=$T/manifests/T2_BASE_MANIFEST_$ARM.json
L=$(mktemp); trap 'rm -f "$L" "$P.tmp"' EXIT
( cd $T && sha256sum -c --quiet PINS_T2CT_GATE1.txt ) || { echo "the gate-1 PIN no longer verifies"; exit 1; }
awk '{print $2}' $T/PINS_T2CT_GATE1.txt | grep -E '\.py$' >> "$L"
[ $(sort -u "$L" | wc -l) -ge 100 ] || { echo "source list too short"; exit 1; }
printf '%s\n' $T/out/gate1/GATE1_OK.json $T/out/gate1/PINS_at_start.txt $ST/t2ct_gate1_20261129.cmd $ST/t2ct_gate1_20261129.log \
  $ST/t2ct_gate1_20261129.status $T/PINS_T2CT_GATE1.txt $APPLIED >> "$L"
if [ "$ARM" = CURT2 ]; then
  ( cd $T && sha256sum -c --quiet PINS_T2CT_CURB.txt ) || { echo "the CUR-B PIN no longer verifies"; exit 1; }
  printf '%s\n' $T/out/curb/CURB_OK.json $T/out/curb/gnest_gate.json $T/out/curb/gnest_preflight.json $T/out/curb/PINS_at_start.txt \
    $T/PINS_T2CT_CURB.txt $ST/t2ct_curb_20261129.cmd $ST/t2ct_curb_20261129.log $ST/t2ct_curb_20261129.status >> "$L"
fi
for s in 42 43 44; do
  printf '%s\n' $TD/stageV6/cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s$s.cmd $TD/stageV6/cmds_v6f/td1_nus_V6fK64apG0PS_N9_s$s.cmd \
    $TD/stageV6/cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s$s.cmd >> "$L"
  for x in coco_V6c1fK64apG0PSLT10W15 nus_V6fK64apG0PS flickr_V6fK64apG0PS; do echo $TD/stageTCX/cmds/td1_${x}CPDXB_N59_s$s.cmd >> "$L"; done
done
printf '%s\n' $TD/stageV8/cmds/td1_coco_V6c1fK64apG0PSLT10W15CPD_N44_s42.cmd $TD/stageV8/cmds/td1_nus_V6fK64apG0PSCPD_N9_s42.cmd \
  $TD/stageV8/cmds/td1_flickr_V6fK64apG0PSCPD_N9_s42.cmd >> "$L"
$PYI -I -c "
import json, sys
m = json.load(open('$MAN'))
assert m['version'] == 1 and m['complete'] is True and m['arm'] == sys.argv[1] and len(m['entries']) == 9
print(m['base_record'][0])
for e in m['entries']:
    assert e['arm'] == sys.argv[1]
    for r in e['files'].values():
        print(r['path'])" "$ARM" >> "$L"
for d in mscoco_clip_tokens_s1_v6c1f nuswide_clip_tokens_s1_v6f flickr25k_clip_tokens_s1_v6f; do
  for f in $(ls $CD/$d | grep -v -E '^visual_tokens(_aug[01])?\.f16\.npy$'); do echo $CD/$d/$f >> "$L"; done; done
printf '%s\n' $HF/config.json $HF/pytorch_model.bin >> "$L"
printf '%s\n' $T/gen_t2ct.py $T/check_t2ct_gnest.py $T/check_t2ct_t2.py $T/run_t2ct_t2.sh $T/run_t2ct_curb.sh $T/make_t2ct_t2_pins.sh \
  $T/build_t2_base_manifest.py $T/run_t2_mutants.py $T/tests/test_t2ct_t2.py $T/tests/test_t2ct_t2_pins.py $T/run_t2_pin_builder_mutants.py \
  $T/run_t2_focus3.py $T/t2_closure_check.py $T/mutants_t2_run1.json $T/mutants_t2_focus3_20261130.json \
  $T/PREREGISTRATION_T2CT.md \
  $T/PREREGISTRATION_T2CT_AMEND1.md $T/PREREGISTRATION_T2CT_AMEND2.md $T/tmux_local_run.sh $T/tests/test_tmux_local_run.py >> "$L"
ls $T/cmds/*.cmd >> "$L"; ls $T/manifests/*.json >> "$L"; ls $T/mutants_t2_pin_builder_20261129*.txt >> "$L"; ls $T/pre_t2_run2/* >> "$L"
printf '%s\n' $ST/t2ct_t2_mutants_run1_20261129.cmd $ST/t2ct_t2_mutants_run1_20261129.log $ST/t2ct_t2_mutants_run1_20261129.status \
  $ST/t2ct_t2_focus3_20261130.cmd $ST/t2ct_t2_focus3_20261130.log $ST/t2ct_t2_focus3_20261130.status >> "$L"   # battery / focus tmux records
for f in $T/mutants_t2_run2_CANCELLED_20261130.txt $ST/t2ct_t2_mutants_run2_20261129.cmd $ST/t2ct_t2_mutants_run2_20261129.log \
  $ST/t2ct_t2_mutants_run2_20261129.status; do [ ! -e "$f" ] || echo "$f" >> "$L"; done      # cancelled run 2: listed if present
[ $(ls $T/cmds/*.cmd | wc -l) -eq 29 ] || { echo "expected 29 command files"; exit 1; }
[ $(ls $T/manifests/*.json | wc -l) -eq 5 ] || { echo "expected 5 manifests (G-nest v1 + v2, G-reuse, T2 CURT2 + CPDT2)"; exit 1; }
sort -u "$L" | while read -r f; do [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }; done
sort -u "$L" | xargs -d '\n' sha256sum > "$P.tmp"
[ "$(wc -l < "$P.tmp")" -eq "$(sort -u "$L" | wc -l)" ] || { echo "hashing produced an incomplete list; not issued"; exit 1; }
sha256sum -c --quiet "$P.tmp" || { echo "the new PIN list does not verify; not issued"; exit 1; }
ln -- "$P.tmp" "$P" || { echo "$P exists or cannot be created; not overwritten, not issued"; exit 1; }
echo "$P: $(wc -l < "$P") entries"
echo PINS_OK
sha256sum "$P"
