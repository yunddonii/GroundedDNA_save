#!/usr/bin/env bash
# Writes PINS_T2CT_GATE1.txt (sha256sum format) once (2026-11-29, T2CT gate 1). Contents (one line per distinct path):
#   sources : every .py of stageBB/PINS_BB_VTB2.txt (the traced trainer / entry / compact_save set of the last training on this tree,
#             minus the gdna_bb_dev tool files), every .py of stageT2C/PINS_T2C.txt (the extraction / scorer closure used on 11-29),
#             every module the SR attempt-2 extraction recorded (CPD_flickr_s42.json imported_sources), the applied new test, the
#             command-generator chain (stageTCX/gen_tcx.py, stageV8/gen_step.py, gen_seeds.py, storage_entry_r7.py) and the gate-check
#             dependencies (stageTCX/nest_gate.py, stageCK/compact_save.py), all RE-HASHED now (the applied tree)
#   data    : the 9 CURRENT seed commands, the 3 11-24 CPD s42 commands, the 9 TCX BASE (XB) commands the generator check reads;
#             the 11-24 CPD Flickr s42 reference (args.txt, log.csv, config.pt, e004 checkpoint + sidecar + args.txt);
#             the TCX BASE Flickr s42 args.txt; the Flickr cache dir except the visual_tokens arrays; the CLIP snapshot
#   own     : gen_t2ct.py, check_t2ct.py, gmech_harness.py, run_t2ct_gate1.sh, make_t2ct_gate1_pins.sh, build_t2ct_manifests.py,
#             run_gate1_mutants.py, tests/test_t2ct_gate1.py, cmds/*.cmd (29), manifests/*.json (3), PREREGISTRATION_T2CT.md, AMEND1,
#             AMEND2, tmux_local_run.sh
# Refuses to overwrite; any missing file or hashing failure leaves no PINS file (tmp -> rename only on success).
set -euo pipefail
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT; TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
WT=/home/yschoi/gdna_textdiag
P=$T/PINS_T2CT_GATE1.txt; [ ! -e $P ] || { echo "$P exists"; exit 1; }
HF=/home/yschoi/.cache/huggingface/hub/models--openai--clip-vit-base-patch16/snapshots/57c216476eefef5ab752ec549e440a49ae4ae5f3
R=/home/yschoi/GroundedDNA/result; SUF=+bs+64+e+60+proj_lr+0.001; CD=/home/yschoi/gdna_cache_dense
L=$(mktemp); trap 'rm -f "$L" "$P.tmp"' EXIT
awk '{print $2}' $TD/stageBB/PINS_BB_VTB2.txt | grep -E '\.py$' | grep -v '/gdna_bb_dev/' >> "$L"
awk '{print $2}' $TD/stageT2C/PINS_T2C.txt | grep -E '\.py$' >> "$L"
/home/yschoi/.conda/envs/dna_hashing/bin/python -I -c "import json; [print(k) for k in json.load(open('$TD/stageSR/out/codes_attempt2_20261125/CPD_flickr_s42.json'))['imported_sources']]" >> "$L"
printf '%s\n' $WT/tests/test_codon_input_mix.py $TD/stageTCX/gen_tcx.py $TD/stageV8/gen_step.py $TD/stageV8/gen_seeds.py \
  $TD/stageV8/storage_entry_r7.py $TD/stageTCX/nest_gate.py $TD/stageCK/compact_save.py >> "$L"
[ $(sort -u "$L" | wc -l) -ge 80 ] || { echo "source list too short"; exit 1; }
for s in 42 43 44; do
  printf '%s\n' $TD/stageV6/cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s$s.cmd $TD/stageV6/cmds_v6f/td1_nus_V6fK64apG0PS_N9_s$s.cmd \
    $TD/stageV6/cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s$s.cmd >> "$L"
  for x in coco_V6c1fK64apG0PSLT10W15 nus_V6fK64apG0PS flickr_V6fK64apG0PS; do echo $TD/stageTCX/cmds/td1_${x}CPDXB_N59_s$s.cmd >> "$L"; done
done
printf '%s\n' $TD/stageV8/cmds/td1_coco_V6c1fK64apG0PSLT10W15CPD_N44_s42.cmd $TD/stageV8/cmds/td1_nus_V6fK64apG0PSCPD_N9_s42.cmd \
  $TD/stageV8/cmds/td1_flickr_V6fK64apG0PSCPD_N9_s42.cmd >> "$L"
D=$R/261124+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPD_N9_s42$SUF
printf '%s\n' $D/args.txt $D/log.csv $D/config.pt $D/epoch_ckpt/e004/model_state_dict.pth $D/epoch_ckpt/e004/model_state_dict.pth.runtime.json \
  $D/epoch_ckpt/e004/args.txt $R/261128+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPDXB_N59_s42$SUF/args.txt >> "$L"
for f in $(ls $CD/flickr25k_clip_tokens_s1_v6f | grep -v -E '^visual_tokens(_aug[01])?\.f16\.npy$'); do echo $CD/flickr25k_clip_tokens_s1_v6f/$f >> "$L"; done
printf '%s\n' $HF/config.json $HF/pytorch_model.bin >> "$L"
printf '%s\n' $T/gen_t2ct.py $T/check_t2ct.py $T/gmech_harness.py $T/run_t2ct_gate1.sh $T/make_t2ct_gate1_pins.sh $T/build_t2ct_manifests.py \
  $T/run_gate1_mutants.py $T/tests/test_t2ct_gate1.py $T/PREREGISTRATION_T2CT.md $T/PREREGISTRATION_T2CT_AMEND1.md \
  $T/PREREGISTRATION_T2CT_AMEND2.md $T/tmux_local_run.sh $T/tests/test_tmux_local_run.py $T/INCIDENT_disk_full_20261129.txt $T/run_gate1_mutants_supp.py $T/import_closure_check.py >> "$L"
ls $T/cmds/*.cmd >> "$L"; ls $T/manifests/*.json >> "$L"
[ $(ls $T/cmds/*.cmd | wc -l) -eq 29 ] || { echo "expected 29 command files"; exit 1; }
[ $(ls $T/manifests/*.json | wc -l) -eq 3 ] || { echo "expected 3 manifests (G-nest v1 + v2, G-reuse)"; exit 1; }
sort -u "$L" | while read -r f; do [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }; done
sort -u "$L" | xargs -d '\n' sha256sum > $P.tmp
mv $P.tmp $P
echo "$P: $(wc -l < $P) entries"; ( cd $T && sha256sum -c --quiet $P ) && echo PINS_OK
sha256sum $P
