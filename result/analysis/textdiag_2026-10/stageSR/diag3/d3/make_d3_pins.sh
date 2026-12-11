#!/usr/bin/env bash
# Builds PINS_D3.txt (refuses to overwrite). Pinned: the D3 folder's tool / tests / runner / mutation script / manifest builder
# / manifest; the shared-tree sources the reference path imports (traced 2026-11-26: dna_utils + models import closure of
# dna_utils.clip_suffix_identity and models.pretrained_backbone_clip); the meta.json of the six prefix caches the nine runs
# name (identity source). Not pinned (verified at run time instead): the 39 checkpoints (sha = each run's own runtime record,
# listed in the manifest), args.txt / runtime sidecars (sha in the manifest), the CLIP snapshot files (hashes checked by
# verify_local_clip_snapshot against the cache meta).
set -euo pipefail
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/diag3/d3
T=/home/yschoi/gdna_textdiag
C=/home/yschoi/gdna_cache_dense
P=$D/PINS_D3.txt
[ ! -e "$P" ] || { echo "$P exists"; exit 1; }
TMP=$(mktemp "$D/.pins.XXXXXX")
{
  sha256sum $D/d3_shift.py $D/d3_manifest.py $D/d3_manifest.json $D/run_d3.sh $D/run_d3_mutants.py $D/make_d3_pins.sh \
            $D/tests/test_d3_shift.py $D/tests/fake_runner_check.sh
  for f in dna_utils/__init__.py dna_utils/bio_constraints.py dna_utils/clip_suffix_identity.py dna_utils/csv_logger.py \
           dna_utils/dna_code_utils.py dna_utils/text_description_processor.py dna_utils/training_utils.py \
           dna_utils/visualization.py dna_utils/vlm_qwen25_descriptions.py models/__init__.py models/adapters.py \
           models/pretrained_backbone.py models/pretrained_backbone_clip.py models/semantic_router.py models/sparse_ot.py \
           models/text_encoder.py models/visual_encoder.py; do sha256sum $T/$f; done
  for c in flickr25k_clip_tokens_s1_v6f_pfx10 nuswide_clip_tokens_s1_v6f_pfx10 mscoco_clip_tokens_s1_v6c1f_pfx10 \
           flickr25k_clip_tokens_s1_v6f_pfx10t nuswide_clip_tokens_s1_v6f_pfx10t mscoco_clip_tokens_s1_v6c1f_pfx10t; do
    sha256sum $C/$c/meta.json; done
} > "$TMP"
mv "$TMP" "$P"
sha256sum -c --quiet "$P"
echo "$(wc -l < $P) entries; $(sha256sum $P)"
