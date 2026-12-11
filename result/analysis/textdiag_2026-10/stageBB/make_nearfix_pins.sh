#!/usr/bin/env bash
# Stage BB near recovery (2026-11-25): write PINS_BB_NEARFIX_20261125.txt for near_fix_runs.sh. Pins the fixed a3_v2.py and the near call
# path (codon_distance_sharing -> slot_aware_projection, global_stratified -> a3_v2_v6c -> a3_v2_s2c -> a3_v2_s2 (+ validate_pilot) -> a3_v2), the shared
# model / loader / runtime sources and the scripts the scorer imports, check_bb + this recovery's runner / tests / mutants / patch record,
# the FZ and VB2 smoke run artifacts (checkpoint, args, runtime sidecar, log, config), the prefix-cache files the near scorer and the loader
# read (the [N,197,768] prefix arrays are covered by meta.json + the builder report, as in PINS_BB), the ORIGINAL smoke artifacts and the
# original run pins. (2026-11-25, after the v3 pin) also the MAIN scripts/regen_viz_routing.py the scorers parse_args_txt resolves and MAIN
# val_split.py; dna_utils/args_txt_sign.py is covered by dna_utils/*.py. Refuses to overwrite.
set -eu
WT=/home/yschoi/gdna_textdiag; TD=$WT/result/analysis/textdiag_2026-10; O=$TD/stageBB; P=$O/PINS_BB_NEARFIX_20261125.txt
PF=/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_v6f_pfx10; R=/home/yschoi/GroundedDNA/result
[ ! -e $P ] || { echo "$P exists"; exit 1; }
{ for f in $TD/a3_v2.py $TD/precheck/global_stratified.py $TD/stageS2/a3_v2_v6c.py $TD/stageS2/a3_v2_s2c.py $TD/stageS2/a3_v2_s2.py $TD/stageS2/validate_pilot.py \
     $TD/stageRA/codon_distance_sharing.py $TD/stageRA/slot_aware_projection.py \
     $WT/model_siglip2.py $WT/loss_siglip2.py $WT/train_siglip2.py $WT/config.py $WT/dataloaders.py $WT/scripts/slot_role_probe.py $WT/scripts/regen_viz_routing.py /home/yschoi/GroundedDNA/scripts/regen_viz_routing.py /home/yschoi/GroundedDNA/val_split.py \
     $(ls $WT/models/*.py $WT/dna_utils/*.py | sort) \
     $O/check_bb.py $O/near_fix_runs.sh $O/make_nearfix_pins.sh $O/tests/test_a3_v2_cache_paths.py $O/tests/mutants_a3_v2_cache.py $O/tests/mutants_a3_v2_cache.log \
     $O/near_fix_20261125/a3_v2.orig.py $O/near_fix_20261125/a3_v2.patched.py $O/near_fix_20261125/a3_v2_lazy_cache_20261125.diff $O/near_fix_20261125/APPLIED_AT.txt $O/near_fix_20261125/near_fix_runs_manifest_rc.diff $O/near_fix_runs_0ae7063c_superseded.sh $O/PINS_BB_NEARFIX_20261125_v1_409db1a0.txt $O/near_fix_20261125/fake_ok.out $O/near_fix_20261125/fake_manfail.out $O/near_fix_20261125/fake_rerun.out \
     $O/PINS_BB_FZ.txt $O/PINS_BB_VB2.txt $O/run_bb.sh; do sha256sum $f; done
  for a in FZ VB2; do d=$(ls -d $R/*_td1_flickr_V6fK64apG0PS${a}SMK_s42+bs+64+e+60+proj_lr+0.001)
    for f in model_state_dict.pth model_state_dict.pth.runtime.json args.txt log.csv config.pt; do sha256sum $d/$f; done
    find $O/out/${a}_smoke -type f | sort | xargs sha256sum; done
  find $PF -maxdepth 1 -type f \( -name 'meta.json' -o -name 'SLOT_MAP.json' -o -name 'image_ids.json' -o -name '*rows.npy' -o -name 'has_text.bool.npy' \
    -o -name 'captions_*.jsonl' -o -name 'text_whiten_*' -o -name 'text_part.f16.npy' -o -name 'visual_global*.f16.npy' \) | sort | xargs sha256sum; } > $P
echo "$P: $(wc -l < $P) entries"; ( cd $O && sha256sum -c --quiet $P ) && echo PINS_OK
