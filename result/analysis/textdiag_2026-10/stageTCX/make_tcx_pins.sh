#!/usr/bin/env bash
# Writes PINS_TCX.txt (sha256sum format) once. Contents (one line per distinct path):
#   sources: every .py of stageBB/PINS_BB_VTB2.txt (the traced trainer / entry / compact_save / scorer set of the last training on this
#            tree, re-verified unchanged 2026-11-28) except the gdna_bb_dev tool files, re-hashed now; + stageWD/fidelity_harness.py,
#            stageSR/tcrt/tau_evidence.py, stageV8/gen_step.py, stageV8/gen_seeds.py (the generator's verified CURRENT loads)
#   data:    the 9 CURRENT seed commands the generator reads, the 3 11-24 CPD s42 command files, the 3 11-24 CPD s42 reference runs'
#            args.txt, log.csv and epoch checkpoints up to the primary endpoint (+ their runtime sidecars), the three dataset cache dirs
#            except the visual_tokens*.f16.npy arrays, the pretrained CLIP snapshot (config.json, pytorch_model.bin, revision 57c21647)
#   own:     gen_tcx.py, check_tcx.py, nest_gate.py, smoke_gate_tcx.py, run_tcx.sh, make_tcx_pins.sh, run_tcx_mutants.py, tests/*.py, cmds/*.cmd (20),
#            PREREGISTRATION_TCX.md, PREREGISTRATION_TCX_AMEND1.md (v2, 2026-11-28 20:1x; v1 list kept as PINS_TCX_v1_98c4fa57.txt); v3 (after the smoke) + smoke_evidence.py + run_tcx_mutants_v3.py (the post-smoke mutation driver; run_tcx_mutants.py stays at its smoke-time bytes 21100cc1); v2 kept as PINS_TCX_v2_38e83d07.txt
# Refuses to overwrite; any hashing failure leaves no PINS_TCX.txt (tmp -> rename only on success).
set -euo pipefail
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTCX; TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
P=$T/PINS_TCX.txt; [ ! -e $P ] || { echo "$P exists"; exit 1; }
HF=/home/yschoi/.cache/huggingface/hub/models--openai--clip-vit-base-patch16/snapshots/57c216476eefef5ab752ec549e440a49ae4ae5f3
R=/home/yschoi/GroundedDNA/result; SUF=+bs+64+e+60+proj_lr+0.001; CD=/home/yschoi/gdna_cache_dense
L=$(mktemp); trap 'rm -f "$L" "$P.tmp"' EXIT
awk '{print $2}' $TD/stageBB/PINS_BB_VTB2.txt | grep -E '\.py$' | grep -v '/gdna_bb_dev/' >> "$L"
[ $(wc -l < "$L") -ge 70 ] || { echo "source list too short"; exit 1; }
printf '%s\n' $TD/stageWD/fidelity_harness.py $TD/stageSR/tcrt/tau_evidence.py $TD/stageV8/gen_step.py $TD/stageV8/gen_seeds.py >> "$L"
for s in 42 43 44; do
  printf '%s\n' $TD/stageV6/cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s$s.cmd $TD/stageV6/cmds_v6f/td1_nus_V6fK64apG0PS_N9_s$s.cmd \
    $TD/stageV6/cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s$s.cmd >> "$L"
done
printf '%s\n' $TD/stageV8/cmds/td1_coco_V6c1fK64apG0PSLT10W15CPD_N44_s42.cmd $TD/stageV8/cmds/td1_nus_V6fK64apG0PSCPD_N9_s42.cmd \
  $TD/stageV8/cmds/td1_flickr_V6fK64apG0PSCPD_N9_s42.cmd >> "$L"
for x in "mscoco coco V6c1fK64apG0PSLT10W15 44" "nuswide nus V6fK64apG0PS 9" "flickr25k flickr V6fK64apG0PS 9"; do
  set -- $x; D=$R/261124+$1_setting1_td1_$2_$3CPD_N$4_s42$SUF
  printf '%s\n' $D/args.txt $D/log.csv >> "$L"
  for e in $(seq 4 5 $4); do E=$(printf 'e%03d' $e); printf '%s\n' $D/epoch_ckpt/$E/model_state_dict.pth $D/epoch_ckpt/$E/model_state_dict.pth.runtime.json >> "$L"; done
done
for c in mscoco_clip_tokens_s1_v6c1f nuswide_clip_tokens_s1_v6f flickr25k_clip_tokens_s1_v6f; do
  for f in $(ls $CD/$c | grep -v -E '^visual_tokens(_aug[01])?\.f16\.npy$'); do echo $CD/$c/$f >> "$L"; done
done
printf '%s\n' $HF/config.json $HF/pytorch_model.bin >> "$L"
printf '%s\n' $T/gen_tcx.py $T/check_tcx.py $T/nest_gate.py $T/smoke_gate_tcx.py $T/run_tcx.sh $T/make_tcx_pins.sh $T/run_tcx_mutants.py $T/run_tcx_mutants_v3.py $T/smoke_evidence.py $T/PREREGISTRATION_TCX.md $T/PREREGISTRATION_TCX_AMEND1.md >> "$L"
ls $T/tests/*.py >> "$L"; ls $T/cmds/*.cmd >> "$L"
[ $(ls $T/cmds/*.cmd | wc -l) -eq 20 ] || { echo "expected 20 command files"; exit 1; }
sort -u "$L" | while read -r f; do [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }; done
sort -u "$L" | xargs -d '\n' sha256sum > $P.tmp
mv $P.tmp $P
echo "$P: $(wc -l < $P) entries"; ( cd $T && sha256sum -c --quiet PINS_TCX.txt ) && echo PINS_OK
sha256sum $P
