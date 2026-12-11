#!/usr/bin/env bash
# Write PINS_SRB_s42.txt once (tmp -> rename; refuses an existing pin file). Pinned: the SRB tools and tests, the runner,
# the manifest, the D6 provenance record, the 2026-11-09 OH files, every baseline/*.py source (the model builder imports
# method modules dynamically, so the whole package is pinned), and the SR scoring pin file itself.
set -euo pipefail
B=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline
G=/home/yschoi/GroundedDNA
P=$B/PINS_SRB_s42.txt
[ ! -e "$P" ] || { echo "exists: $P"; exit 4; }
{
  sha256sum $B/srb_*.py $B/run_srb.sh $B/tests/conftest.py $B/tests/test_srb.py $B/tests/test_srb_runner.py $B/manifest/SRB_MANIFEST_s42.json
  sha256sum $G/docs/paper_draft/tables/d6_validation_selected_30bit/provenance.json
  sha256sum $G/result/analysis/current_vs_oh_decoding_20261109/oh/coco_T10W15_s42.npz \
            $G/result/analysis/current_vs_oh_decoding_20261109/oh/coco_T10W15_s42.audit.json
  find $G/baseline -name "*.py" -print0 | sort -z | xargs -0 sha256sum
  sha256sum $B/../SCORE_PINS_attempt2_20261125.txt
} > "$P.tmp"
mv "$P.tmp" "$P"
wc -l "$P"
sha256sum -c --quiet "$P" && echo "verify ok"
