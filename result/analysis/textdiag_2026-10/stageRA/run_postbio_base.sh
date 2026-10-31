#!/usr/bin/env bash
# Addendum PB: global_stratified on the bio-projected codes of the v6 base finals (COCO N44, NUS / Flickr N9, s42-44), current DP (BIO) and
# global-first tie-break (BIOG); CPU only, all in parallel; ends with an "N of N" count. Pre-projection scores = stageRA/cwm_D_<ds>/gstrat.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=stageRA/postbio
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
pids=(); n=0
for spec in "coco|mscoco_setting1_td1_coco|V6c1fK64apG0PS|44|mscoco_clip_tokens_s1_v6c1f|captions_axes_v6r3a.jsonl|v6o|" \
            "nus|nuswide_setting1_td1_nus|V6fK64apG0PS|9|nuswide_clip_tokens_s1_v6f|captions_axes_v6r1.jsonl|v6c|" \
            "flickr25k|flickr25k_setting1_td1_flickr|V6fK64apG0PS|9|flickr25k_clip_tokens_s1_v6f|captions_axes_v6r1.jsonl|v6c|--extra_rows_from_caption_file"; do
  IFS='|' read -r ds pre arm N cache capf axes extra <<< "$spec"
  for s in 42 43 44; do
    d=$(ls -d $R/*+${pre}_${arm}_N${N}_s${s}+bs+64+e+60+proj_lr+0.001)/epoch_ckpt/$(printf e%03d $N); [ -d "$d" ] || { echo "missing $d"; exit 1; }
    nm=${pre}_${arm}_N${N}_s${s}__$(printf e%03d $N)
    for m in BIO BIOG; do mkdir -p $O/$m/$ds; n=$((n + 1))
      [ -s $O/$m/$ds/$nm.json ] || { timeout 3600 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode $m -- precheck/global_stratified.py --axes $axes --boot 200 \
        --oracle_mix 0.0 1.0 --caption_file $C/$cache/$capf --reference_text_cache $C/$cache $extra --result_dir $d --out $O/$m/$ds/$nm.json > $O/$m/$ds/$nm.log 2>&1 & pids+=($!); }
    done
  done
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
k=$(ls $O/BIO/*/*.json $O/BIOG/*/*.json 2>/dev/null | wc -l); echo "scored $k of $n"; [ "$k" -eq "$n" ] || rc=1
exit "$rc"
