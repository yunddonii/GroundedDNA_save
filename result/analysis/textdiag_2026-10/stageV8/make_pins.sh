#!/usr/bin/env bash
# Stage V8: write PINS_<ARM>.txt (sources, tests of the new flag, entry, base commands, scorers, readers, stage scripts and protocol, the arm's
# commands, the before-side files). Refuses to overwrite. Usage: make_pins.sh ARM
set -eu
ARM=$1; WT=/home/yschoi/gdna_textdiag; TD=$WT/result/analysis/textdiag_2026-10; O=$TD/stageV8; P=$O/PINS_$ARM.txt
[ ! -e $P ] || { echo "$P exists"; exit 1; }
ls $O/cmds/*PS${ARM}SMK*_s42.cmd > /dev/null
{ for f in $WT/model_siglip2.py $WT/loss_siglip2.py $WT/train_siglip2.py $WT/config.py $WT/models/semantic_router.py $WT/dataloaders.py $WT/tests/test_cibhash_visual_token_stage.py $WT/tests/test_caption_relation.py $WT/dna_utils/caption_relation.py $WT/tests/test_codon_bihalf.py $WT/tests/test_caption_relation_exclude.py $WT/tests/test_rla_local_off.py $WT/tests/test_cibhash_slot_norm.py $O/PREREGISTRATION_R3_BHC.md $O/PREREGISTRATION_R3_COMBO.md $O/PREREGISTRATION_R3_RLO.md $WT/tests/test_codon_relation.py $O/PREREGISTRATION_R4_CIR.md $WT/tests/test_text_hash_clean.py $O/PREREGISTRATION_R5_TXDS.md $WT/tests/test_routing_dustbin.py $WT/tests/test_null_stats.py $O/PREREGISTRATION_R6_NULL.md $O/DESIGN_R6_NULL_GLOBAL.md $O/null_stats.py $O/run_null_stats.sh $O/compare_combo.py $WT/tests/test_routing_pool_hard.py $WT/tests/test_slot_recon.py $O/DESIGN_R7_HARDPOOL_SLOTDEC.md $O/slot_redundancy.py $O/run_slot_redundancy.sh $O/storage_entry_r7.py $O/r7_checks/fixture_checkers.py $O/r7_checks/fixture_mutants.py $O/r7_checks/battery.py $WT/tests/test_pool_hard_slot_recon.py $O/PREREGISTRATION_R8_HPSD.md $O/r7_checks/battery_r8.py \
   $TD/stagePCM/relation/pcm_rel_coco.npz $TD/stagePCM/relation/pcm_rel_coco.json $TD/stagePCM/relation/pcm_rel_nus.npz $TD/stagePCM/relation/pcm_rel_nus.json $TD/stagePCM/relation/pcm_rel_flickr25k.npz $TD/stagePCM/relation/pcm_rel_flickr25k.json \
   $TD/stageV6/fixed_sgp_lr05/storage_entry.py $TD/stageV6/cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s42.cmd $TD/stageV6/cmds_v6f/td1_nus_V6fK64apG0PS_N9_s42.cmd $TD/stageV6/cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd \
   $TD/stageRA/postbio_score.py $TD/stagePD/codon_word_decoding.py $TD/stagePD/offline_mideval.py $TD/stageRA/codon_distance_sharing.py $TD/stageRA/collision_decomp.py $TD/precheck/global_stratified.py \
   $TD/stageV7/u2_usage.py $TD/stageV7/summarize_u2.py $TD/stageV7/summarize_u2v3.py $TD/stageV7/summarize_u2v4.py $TD/stageV7/check_u2v4.py $TD/stageV7/PREREGISTRATION_U2.md \
   $TD/stageV7/out_v4/summary_u2.json $O/gen_step.py $O/compare_step.py $O/run_step.sh $O/check_step.py $O/PREREGISTRATION.md $O/PREREGISTRATION_AMEND1.md \
   $(ls $O/cmds/*PS${ARM}SMK*_s42.cmd) $(ls $O/cmds/*${ARM}_N*_s42.cmd 2>/dev/null); do sha256sum $f; done
  find $TD/stageV7/out_v4/CURRENT $O/out/CURRENT/usage -name '*.json' | sort | xargs sha256sum; } > $P
echo "$P: $(wc -l < $P) entries"; ( cd $O && sha256sum -c --quiet $P ) && echo PINS_OK
