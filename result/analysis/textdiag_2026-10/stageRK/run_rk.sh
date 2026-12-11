#!/usr/bin/env bash
# Router screen R0-R3 (2026-11-02; router_cbm_review_20261102.txt). No training. seed 42, the three working parents. CPU scorers through
# rk_score.py (+ postbio BIOG where the existing chain uses it): offline_mideval, codon_word_decoding, codon_distance_sharing, collision_decomp
# for R1 / R2 / R3 (R0 = the existing CURRENT outputs, read by summarize_rk.py); COCO router_probe (GT maps, deployment mode D, 1,000 held-out
# rows) for R0-R3 through the same wrapper with GDNA_SNAP = the live (idle) worktree. "N of N"; exits with the failing status.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=$TD/stageRK
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
par() { case $1 in
  coco) echo "$R/261031+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e044";;
  nus) echo "$R/261022+nuswide_setting1_td1_nus_V6fK64apG0PS_N9_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e009";;
  flickr25k) echo "$R/261022+flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e009";; esac; }
grp() { case $1 in coco) echo coco_T10W15;; nus) echo nus_base;; flickr25k) echo flickr25k_base;; esac; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
score() { local m=$1 ds=$2 k=$3 n d o W; n=$(grp $ds)_s42; d=$(par $ds 42); cfg $ds; o=$O/out/$m/$k; mkdir -p $o; [ -s $o/$n.json ] && return 0
  W="$PY $O/rk_score.py --mode $m --"
  case $k in
    mideval) timeout 3600 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $W stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $W stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    probe) timeout 3600 nice -n 10 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 GDNA_SNAP=/home/yschoi/gdna_textdiag \
      $W stageRA/router_probe.py --run $(dirname $(dirname $d)) --ckpt epoch_ckpt/$(basename $d)/model_state_dict.pth --targets stageRA/coco_targets_v6c1f.npz --modes D --n 1000 --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
export -f par grp cfg score; export PY R C O ENVR
rc=0; J=$O/jobs.txt; : > $J
for m in R1 R2 R3; do for ds in coco nus flickr25k; do for k in mideval decoding near collision; do echo "$m $ds $k" >> $J; done; done; done
for m in R0 R1 R2 R3; do echo "$m coco probe" >> $J; done
echo "jobs: $(wc -l < $J) (expected 40)"
xargs -P 20 -L 1 bash -c 'score "$0" "$1" "$2"' < $J || rc=1
for m in R1 R2 R3; do for k in mideval decoding near collision; do n=$(ls $O/out/$m/$k/*_s42.json 2>/dev/null | wc -l); echo "scored $m $k: $n of 3"; [ $n -eq 3 ] || rc=1; done; done
np=$(ls $O/out/R*/probe/coco_T10W15_s42.json 2>/dev/null | wc -l); echo "probe: $np of 4"; [ $np -eq 4 ] || rc=1
bad=$(for f in $O/out/R[123]/*/*.log; do grep -q '^\[rk\] {"mode": "R[123]", "patched_calls": [1-9]' $f && grep -q '"ctrl_maxdiff_vs_premask": 0\.0\|"ctrl_maxdiff_vs_premask": [0-9.]*e-\(0[6-9]\|[1-9][0-9]\)' $f || echo $f; done | wc -l)
echo "R1-R3 logs without a fired patch and a passing UOT control: $bad"; [ "$bad" -eq 0 ] || rc=1
env -u PYTHONPATH $PY $O/summarize_rk.py || rc=1
echo "run_rk rc=$rc $(date '+%F %T')"; exit "$rc"
