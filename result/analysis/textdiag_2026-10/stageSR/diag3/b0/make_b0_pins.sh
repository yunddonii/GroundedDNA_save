#!/usr/bin/env bash
# Builds PINS_B0.txt (v2; refuses to overwrite; v1 kept as PINS_B0_v1_eaf5e15b.txt). Pinned:
#   B0 folder: tool, tests, runner, mutation script, this builder
#   traced import set (2026-11-26): static imports of the tool's modules + the module set the SR attempt-2 extraction recorded
#     for building this same model class from this same checkpoint (stageRA wrapper excluded: B0 does not use it)
#   SR scoring inputs: sr_*.py, diag_d1d2.py, lexicons, setting1 ID lists, instances_val2014, COCO 2014 captions (axes)
#   the validated CURRENT s42 code file + its extraction sidecar + V4 record
#   CURRENT run: e044 checkpoint, its runtime sidecar, e044 args.txt
#   training cache small files + text_part.f16.npy + has_text + the per-slot whitening npz (+ meta) + slot map
# Not pinned: the visual feature arrays (read for the 64-row equivalence forward only; they enter no B0 value).
set -euo pipefail
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/diag3/b0
S=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR
C=/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f
R="/home/yschoi/GroundedDNA/result/261031+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e044"
TRACE=${1:?traced import list file}
P=$D/PINS_B0.txt
[ ! -e "$P" ] || { echo "$P exists"; exit 1; }
TMP=$(mktemp "$D/.pins.XXXXXX")
{
  sha256sum $D/b0_target.py $D/tests/test_b0_target.py $D/tests/fake_runner_check.sh $D/run_b0.sh $D/run_b0_mutants.py $D/make_b0_pins.sh $D/b0_import_trace.txt
  while read -r f; do sha256sum "$f"; done < "$TRACE"
  sha256sum $S/lexicon_action.txt $S/lexicon_place.txt \
    /home/yschoi/GroundedDNA/dataset/MSCOCO/setting1/train.txt /home/yschoi/GroundedDNA/dataset/MSCOCO/setting1/test.txt \
    /home/yschoi/GroundedDNA/dataset/MSCOCO/setting1/database.txt /home/yschoi/GroundedDNA/dataset/MSCOCO/annotations/instances_val2014.json \
    /home/yschoi/gdna_downloads/coco_captions_2014_20261125/extracted/captions_train2014.json \
    /home/yschoi/gdna_downloads/coco_captions_2014_20261125/extracted/captions_val2014.json \
    $S/out/codes_attempt2_20261125/CURRENT_coco_s42.npz $S/out/codes_attempt2_20261125/CURRENT_coco_s42.json \
    $S/out/codes_attempt2_20261125/CURRENT_coco_s42_v4.json
  sha256sum "$R/model_state_dict.pth" "$R/model_state_dict.pth.runtime.json" "$R/args.txt"
  # v2 B: the sign helper slot_role_probe executes by file path, and the run-root config.pt it reads
  sha256sum /home/yschoi/gdna_textdiag/dna_utils/args_txt_sign.py "$(dirname "$(dirname "$R")")/config.pt"
  sha256sum $C/meta.json $C/image_ids.json $C/opt_train_rows.npy $C/train_all_rows.npy $C/source_rows.npy $C/SLOT_MAP.json \
    $C/text_part.f16.npy $C/has_text.bool.npy $C/text_whiten_v6c1f_perSlot_optTrain.npz $C/text_whiten_v6c1f_perSlot_optTrain.npz.meta.json
} > "$TMP"
mv "$TMP" "$P"
sha256sum -c --quiet "$P"
echo "$(wc -l < $P) entries; $(sha256sum $P)"
