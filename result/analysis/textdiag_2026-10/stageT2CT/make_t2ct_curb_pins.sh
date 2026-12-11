#!/usr/bin/env bash
# Writes PINS_T2CT_CURB.txt (sha256sum format) once (2026-11-29, T2CT CUR-B 9 + G-nest v2). Contents (one line per distinct path):
#   gate-1 identity : PINS_T2CT_GATE1.txt must still verify (so every source the gate-1 run used is unchanged); then every .py it lists
#                     is RE-HASHED here (the trainer / entry / compact_save closure of the applied tree, the generator chain, the nest gate)
#   evidence        : out/gate1/GATE1_OK.json, out/gate1/PINS_at_start.txt, the gate-1 tmux .cmd/.log/.status, PINS_T2CT_GATE1.txt,
#                     the POST_APPLY record of the applied source
#   commands        : the 9 CURRENT seed commands, the 9 TCX BASE (XB) commands and the 3 11-24 CPD s42 commands the generator check reads
#   references      : every file GNEST_REF_MANIFEST_v2.json lists (args.txt, log.csv, config.pt, epoch checkpoints e004..eP + runtime
#                     sidecars of the 9 CURRENT references) and the 9 XB args.txt the new-key values came from
#   data            : the COCO / NUS / Flickr v6 cache dirs except the visual_tokens arrays; the CLIP snapshot
#   own             : gen_t2ct.py, check_t2ct_gnest.py, run_t2ct_curb.sh, this file, build_t2ct_manifests.py, run_curb_mutants.py,
#                     mutants_curb_run2.json, tests/test_t2ct_curb.py, PREREGISTRATION_T2CT.md + AMEND1 + AMEND2, tmux_local_run.sh,
#                     tests/test_tmux_local_run.py, INCIDENT_disk_full_20261129.txt, cmds/*.cmd (29), manifests/*.json (3),
#                     pre_4e_review/* (the pre-fix checker / runner / tests / battery files, the stopped run-1 log, the red record)
#                     tests/test_t2ct_curb_pins.py, tests/test_t2ct_curb_supp_df.py + run_curb_supp_df.py + supp_df_curb_20261129.json (a2),
#                     pre_55_review/* (v1 builder, red record, builder mutants);
#                     tests/test_t2ct_curb_supp_gpu.py + run_curb_supp_gpu.py + its v1 and v2 records (0d), pre_0d_review/* (v1 checker);
#                     the tmux .cmd/.log/.status of battery run 1 / run 2 and of the df / GPU supplement checks
# Not pinned: the dataset split files under /home/yschoi/GroundedDNA/dataset/*/setting1 (hashing test.txt would read the official labels).
# Refuses to overwrite; any missing file or hashing failure leaves no PINS file.
# (v2, supervision 55 CURB-PIN-VERIFY-EXIT) the TEMPORARY list is content-verified first; only a verified list is issued, by an exclusive
# link (never overwrites); a failed verification exits nonzero with no PINS_OK and no issued PIN. v1 87a3539a is in pre_55_review/.
set -euo pipefail
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
P=$T/PINS_T2CT_CURB.txt; [ ! -e $P ] || { echo "$P exists"; exit 1; }
PYI=/home/yschoi/.conda/envs/dna_hashing/bin/python
HF=/home/yschoi/.cache/huggingface/hub/models--openai--clip-vit-base-patch16/snapshots/57c216476eefef5ab752ec549e440a49ae4ae5f3
CD=/home/yschoi/gdna_cache_dense
ST=$TD/stageV8/r7_checks/tmux
APPLIED=/home/yschoi/gdna_bb_dev/t2ct_20261129/POST_APPLY_SHA256.txt
L=$(mktemp); trap 'rm -f "$L" "$P.tmp"' EXIT
( cd $T && sha256sum -c --quiet PINS_T2CT_GATE1.txt ) || { echo "the gate-1 PIN no longer verifies"; exit 1; }
awk '{print $2}' $T/PINS_T2CT_GATE1.txt | grep -E '\.py$' >> "$L"
[ $(sort -u "$L" | wc -l) -ge 100 ] || { echo "source list too short"; exit 1; }
printf '%s\n' $T/out/gate1/GATE1_OK.json $T/out/gate1/PINS_at_start.txt $ST/t2ct_gate1_20261129.cmd $ST/t2ct_gate1_20261129.log \
  $ST/t2ct_gate1_20261129.status $T/PINS_T2CT_GATE1.txt $APPLIED >> "$L"
for s in 42 43 44; do
  printf '%s\n' $TD/stageV6/cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s$s.cmd $TD/stageV6/cmds_v6f/td1_nus_V6fK64apG0PS_N9_s$s.cmd \
    $TD/stageV6/cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s$s.cmd >> "$L"
  for x in coco_V6c1fK64apG0PSLT10W15 nus_V6fK64apG0PS flickr_V6fK64apG0PS; do echo $TD/stageTCX/cmds/td1_${x}CPDXB_N59_s$s.cmd >> "$L"; done
done
printf '%s\n' $TD/stageV8/cmds/td1_coco_V6c1fK64apG0PSLT10W15CPD_N44_s42.cmd $TD/stageV8/cmds/td1_nus_V6fK64apG0PSCPD_N9_s42.cmd \
  $TD/stageV8/cmds/td1_flickr_V6fK64apG0PSCPD_N9_s42.cmd >> "$L"
$PYI -I -c "
import json
m = json.load(open('$T/manifests/GNEST_REF_MANIFEST_v2.json'))
assert m['version'] == 2 and m['complete'] is True and len(m['entries']) == 9
for e in m['entries']:
    for r in e['files'].values():
        print(r['path'])
    print(e['expected_new_keys_source']['path'])" >> "$L"
for d in mscoco_clip_tokens_s1_v6c1f nuswide_clip_tokens_s1_v6f flickr25k_clip_tokens_s1_v6f; do
  for f in $(ls $CD/$d | grep -v -E '^visual_tokens(_aug[01])?\.f16\.npy$'); do echo $CD/$d/$f >> "$L"; done; done
printf '%s\n' $HF/config.json $HF/pytorch_model.bin >> "$L"
printf '%s\n' $T/gen_t2ct.py $T/check_t2ct_gnest.py $T/run_t2ct_curb.sh $T/make_t2ct_curb_pins.sh $T/build_t2ct_manifests.py \
  $T/run_curb_mutants.py $T/mutants_curb_run2.json $T/tests/test_t2ct_curb.py $T/PREREGISTRATION_T2CT.md $T/PREREGISTRATION_T2CT_AMEND1.md \
  $T/PREREGISTRATION_T2CT_AMEND2.md $T/tmux_local_run.sh $T/tests/test_tmux_local_run.py $T/INCIDENT_disk_full_20261129.txt \
  $T/tests/test_t2ct_curb_pins.py $T/tests/test_t2ct_curb_supp_df.py $T/run_curb_supp_df.py $T/supp_df_curb_20261129.json \
  $T/tests/test_t2ct_curb_supp_gpu.py $T/run_curb_supp_gpu.py $T/supp_gpu_curb_20261129.json $T/supp_gpu_curb_20261129_v2.json >> "$L"
ls $T/cmds/*.cmd >> "$L"; ls $T/manifests/*.json >> "$L"; ls $T/pre_4e_review/* $T/pre_55_review/* $T/pre_0d_review/* >> "$L"
ls $ST/t2ct_curb_*_20261129.* >> "$L"           # the battery and supplement tmux records (not the CUR-B run itself)
[ $(ls $T/cmds/*.cmd | wc -l) -eq 29 ] || { echo "expected 29 command files"; exit 1; }
[ $(ls $T/manifests/*.json | wc -l) -eq 3 ] || { echo "expected 3 manifests (G-nest v1 + v2, G-reuse)"; exit 1; }
sort -u "$L" | while read -r f; do [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }; done
sort -u "$L" | xargs -d '\n' sha256sum > "$P.tmp"
[ "$(wc -l < "$P.tmp")" -eq "$(sort -u "$L" | wc -l)" ] || { echo "hashing produced an incomplete list; not issued"; exit 1; }
sha256sum -c --quiet "$P.tmp" || { echo "the new PIN list does not verify; not issued"; exit 1; }
ln -- "$P.tmp" "$P" || { echo "$P exists or cannot be created; not overwritten, not issued"; exit 1; }
echo "$P: $(wc -l < "$P") entries"
echo PINS_OK
sha256sum "$P"
