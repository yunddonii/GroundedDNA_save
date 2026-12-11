#!/usr/bin/env bash
# Stage BB (2026-11-25): write PINS_BB_<ARM>.txt for run_bb.sh (copy of stageV8/make_pins.sh's pattern). Pins: the applied BB source
# (core files + new module + its tests), the CPD base commands + PINS_CPD + storage entry, the stage BB tools / G1V14 check / plan, the
# arm's commands, the scorers and the table rule, the prefix caches' small files (meta, rows, captions, whitening; the [N,197,768] arrays
# are covered by meta.json + the builder's sample report, not re-hashed here), and the verified CLIP snapshot files.
# (2026-11-25, near recovery) also the near scorer call path (a3_v2 chain), the args parser actually resolved (MAIN regen_viz_routing via
# slot_role_probe, args_txt_sign) and MAIN val_split.
# (2026-11-25, D-a cells) also every models/*.py and dna_utils/*.py (lazy imports), the extraction / evaluation sources of both trees,
# resolve_smoke_ok.py + its tests, the recovery smoke_ok / manifest the cells read, the near / real-path pins and SUMMARY; duplicates removed.
# Refuses to overwrite. Usage: make_bb_pins.sh ARM   (ARM = FZ | VB2)
set -eu
ARM=$1; [[ "$ARM" =~ ^(FZ|VB2)$ ]] || { echo "ARM = FZ | VB2"; exit 2; }
WT=/home/yschoi/gdna_textdiag; TD=$WT/result/analysis/textdiag_2026-10; O=$TD/stageBB; V8=$TD/stageV8; P=$O/PINS_BB_$ARM.txt
C=/home/yschoi/gdna_cache_dense; SNAP=/home/yschoi/.cache/huggingface/hub/models--openai--clip-vit-base-patch16/snapshots/57c216476eefef5ab752ec549e440a49ae4ae5f3
DOC=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/plan_backbone_adaptation_20261125.md
[ ! -e $P ] || { echo "$P exists"; exit 1; }
[ "$(ls $O/cmds/*PS${ARM}SMK_s42.cmd $O/cmds/*${ARM}_N*_s42.cmd | wc -l)" -eq 4 ] || { echo "expected 4 $ARM commands"; exit 1; }
{ for f in $WT/model_siglip2.py $WT/loss_siglip2.py $WT/train_siglip2.py $WT/config.py $WT/dataloaders.py $WT/models/semantic_router.py \
     $WT/models/sparse_ot.py $WT/dna_utils/clip_suffix_identity.py $WT/tests/test_clip_vision_suffix.py \
     $V8/storage_entry_r7.py $V8/PINS_CPD.txt $V8/cmds/td1_flickr_V6fK64apG0PSCPDSMK_s42.cmd $V8/cmds/td1_coco_V6c1fK64apG0PSLT10W15CPD_N44_s42.cmd \
     $V8/cmds/td1_flickr_V6fK64apG0PSCPD_N9_s42.cmd $V8/cmds/td1_nus_V6fK64apG0PSCPD_N9_s42.cmd $V8/table_wk3.py \
     $O/run_bb.sh $O/check_bb.py $O/gen_bb.py $O/table_bb.py $O/fz_oldcache_control.py $O/build_prefix_cache.py $O/check_g1v14.py $O/g1v14.sh \
     $O/DB_TEXT_CONSUMERS.md $O/make_bb_pins.sh $DOC $O/tests/test_check_bb_args.py $O/tests/mutants_check_bb_args.py \
     $TD/stageRA/postbio_score.py $TD/stageRA/slot_aware_projection.py $TD/stagePD/codon_word_decoding.py $TD/stagePD/offline_mideval.py \
     $TD/stageRA/codon_distance_sharing.py $TD/stageRA/collision_decomp.py $TD/stageV7/u2_usage.py \
     $TD/a3_v2.py $TD/precheck/global_stratified.py $TD/stageS2/a3_v2_v6c.py $TD/stageS2/a3_v2_v6o.py $TD/stageS2/a3_v2_s2c.py $TD/stageS2/a3_v2_s2.py $TD/stageS2/validate_pilot.py \
     $WT/scripts/slot_role_probe.py $WT/dna_utils/args_txt_sign.py /home/yschoi/GroundedDNA/scripts/regen_viz_routing.py /home/yschoi/GroundedDNA/val_split.py \
     $WT/scripts/regen_viz_routing.py $WT/extraction_siglip2.py $WT/evaluation_siglip2.py /home/yschoi/GroundedDNA/evaluation_siglip2.py \
     $(ls $WT/models/*.py $WT/dna_utils/*.py | sort) \
     $O/resolve_smoke_ok.py $O/tests/test_resolve_smoke_ok.py $O/tests/mutants_resolve_smoke_ok.log $O/realpath_dev_20261125/run_bb_smoke_ok_resolve.diff \
     $O/out_rescore_near_20261125/${ARM}_smoke/smoke_ok.json $O/out_rescore_near_20261125/${ARM}_smoke/RECOVERY_MANIFEST.json \
     $O/PINS_BB_NEARFIX_20261125.txt $O/PINS_BB_REALPATH_20261125.txt $O/out/realpath_20261125/SUMMARY.json \
     $SNAP/config.json $SNAP/pytorch_model.bin \
     $(ls $O/cmds/*PS${ARM}SMK_s42.cmd $O/cmds/*${ARM}_N*_s42.cmd | sort); do sha256sum $f; done
  for d in mscoco_clip_tokens_s1_v6c1f_pfx10 nuswide_clip_tokens_s1_v6f_pfx10 flickr25k_clip_tokens_s1_v6f_pfx10; do
    find $C/$d -maxdepth 1 -type f \( -name 'meta.json' -o -name 'SLOT_MAP.json' -o -name 'image_ids.json' -o -name '*rows.npy' \
      -o -name 'has_text.bool.npy' -o -name 'captions_*.jsonl' -o -name 'text_whiten_*' -o -name 'text_part.f16.npy' \) | sort | xargs sha256sum; done; } | awk '!seen[$2]++' > $P
echo "$P: $(wc -l < $P) entries"; ( cd $O && sha256sum -c --quiet $P ) && echo PINS_OK
