#!/usr/bin/env bash
# Write PINS_D1D2_v2.txt once (tmp -> rename; refuses an existing file). Scope = the traced read set of the production
# entry (2026-11-25 22:5x audit-hook trace of build_axes('coco', with_captions=False) + diag reads):
#   tool, runner, tests; SR import closure (sr_axes, sr_data, sr_metrics, sr_score, sr_text);
#   COCO setting1 train.txt (train rows) + test.txt / database.txt (ID lists for the official-row disjointness assert only;
#   no content of official rows is read or evaluated); both COCO 2014 instance files; the one CURRENT s42 code file and its
#   extraction sidecar / V4 / compat records. Not pinned (not read): the other 20 SR code files, other datasets' lists.
set -euo pipefail
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/diag
S=$(dirname $D)
M=/home/yschoi/GroundedDNA/dataset/MSCOCO
C=$S/out/codes_attempt2_20261125
P=$D/PINS_D1D2_v2.txt
[ ! -e "$P" ] || { echo "exists: $P"; exit 4; }
sha256sum $D/diag_d1d2.py $D/run_d1d2.sh $D/tests/conftest.py $D/tests/test_d1d2.py $D/tests/test_d1d2_launch.py \
  $S/sr_axes.py $S/sr_data.py $S/sr_metrics.py $S/sr_score.py $S/sr_text.py \
  $M/setting1/train.txt $M/setting1/test.txt $M/setting1/database.txt \
  $M/annotations/instances_train2014.json $M/annotations/instances_val2014.json \
  $C/CURRENT_coco_s42.npz $C/CURRENT_coco_s42.json $C/CURRENT_coco_s42_v4.json $C/CURRENT_coco_s42_compat.json > "$P.tmp"
mv "$P.tmp" "$P"; wc -l "$P"; sha256sum -c --quiet "$P" && echo "verify ok"
