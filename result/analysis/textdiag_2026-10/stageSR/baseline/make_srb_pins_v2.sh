#!/usr/bin/env bash
# Write PINS_SRB_s42_v2.txt once (tmp -> rename; refuses an existing file). Scope (22:51 §2-§5) = what the v2 runner and
# tools actually read, by trace / source: SRB tools + tests + runner; manifest v2; D6 provenance; OH old npz + audit;
# every baseline/*.py (the model builder imports method modules dynamically); the SR import closure (sr_axes, sr_data,
# sr_metrics, sr_score, sr_text); build_axes('coco') reads (setting1 train / test / database ID lists, instances_val2014
# categories, COCO 2014 captions train / val, lexicon_action / lexicon_place); the CURRENT s42 code file + its sidecar /
# V4 / compat records (population template and regress input); the regress reference pair + its output record; the SR
# cache's small index files (meta, image ids, opt_train / train_all rows). NOT pinned: the feature array (observed by the
# pilot and enforced for the other 14) and the 14 checkpoints without an earlier record (observed at extraction).
set -euo pipefail
B=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline
S=$(dirname $B)
G=/home/yschoi/GroundedDNA
M=$G/dataset/MSCOCO
K=/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f
C=$S/out/codes_attempt2_20261125
R=$S/out/score_attempt2_20261125
P=$B/PINS_SRB_s42_v2.txt
[ ! -e "$P" ] || { echo "exists: $P"; exit 4; }
{
  sha256sum $B/srb_*.py $B/run_srb.sh $B/tests/conftest.py $B/tests/test_srb.py $B/tests/test_srb_runner.py $B/manifest/SRB_MANIFEST_s42_v2.json
  sha256sum $G/docs/paper_draft/tables/d6_validation_selected_30bit/provenance.json
  sha256sum $G/result/analysis/current_vs_oh_decoding_20261109/oh/coco_T10W15_s42.npz $G/result/analysis/current_vs_oh_decoding_20261109/oh/coco_T10W15_s42.audit.json
  find $G/baseline -name "*.py" -print0 | sort -z | xargs -0 sha256sum
  sha256sum $S/sr_axes.py $S/sr_data.py $S/sr_metrics.py $S/sr_score.py $S/sr_text.py $S/lexicon_action.txt $S/lexicon_place.txt
  sha256sum $M/setting1/train.txt $M/setting1/test.txt $M/setting1/database.txt $M/annotations/instances_val2014.json
  sha256sum /home/yschoi/gdna_downloads/coco_captions_2014_20261125/extracted/captions_train2014.json /home/yschoi/gdna_downloads/coco_captions_2014_20261125/extracted/captions_val2014.json
  sha256sum $C/CURRENT_coco_s42.npz $C/CURRENT_coco_s42.json $C/CURRENT_coco_s42_v4.json $C/CURRENT_coco_s42_compat.json
  sha256sum $R/coco_all_vs_CURRENT_s42.json $R/coco_all_vs_CURRENT_s42_perquery.npz $S/out/score_attempt2_20261125_SHA256.txt
  sha256sum $K/meta.json $K/image_ids.json $K/opt_train_rows.npy $K/train_all_rows.npy
} > "$P.tmp"
mv "$P.tmp" "$P"; wc -l "$P"; sha256sum -c --quiet "$P" && echo "verify ok"
