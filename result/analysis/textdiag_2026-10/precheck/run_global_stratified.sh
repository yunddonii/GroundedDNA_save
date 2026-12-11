#!/usr/bin/env bash
# K1' pre-check 2 runner: global_stratified.py on the deployed codes of existing checkpoints (CPU only, no training).
# COCO N39 / NUS N4 / Flickr N4 for S1b, S1v, S2c, S2n (3 seeds), plus the Stage 4-G Flickr pair B1 (gate ON) and G0
# (gate OFF) as controls. Scoring arguments are exactly those of the earlier scoring of each run family. Output
# precheck/gstrat/<name>.json; every cell runs under a 1,800 s limit; 6 lists in parallel.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
P=result/analysis/textdiag_2026-10/precheck; O=$P/gstrat; L=$P/gstrat_lists; mkdir -p $O $L
R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; V=/data/yschoi/groundeddna_cache_v6prov
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
run() {  # $1 = list file, rest = args for global_stratified.py
  local list=$1; shift; local r=0
  while read -r d; do [ -z "$d" ] && continue
    n=$(basename "$d" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//'); [ -s "$O/$n.json" ] && continue
    timeout 1800 nice -n 10 env -u PYTHONPATH OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 \
      $PY $P/global_stratified.py --result_dir "$d" --out "$O/$n.json" --boot 300 --oracle_mix 0.0 1.0 "$@" > "$O/$n.log" 2>&1 \
      || { echo "$n failed"; r=1; }
  done < "$list"; return $r; }
ls -d $R/*_td1_coco_S1b_N39_s4[234]+* $R/*_td1_coco_S1v_N39_s4[234]+* > $L/coco_old.txt
ls -d $R/*_td1_coco_S2c_N39_s4[234]+* $R/*_td1_coco_S2n_N39_s4[234]+* > $L/coco_s2.txt
ls -d $R/*_td1_nus_S1b_N4_s4[234]+* $R/*_td1_nus_S1v_N4_s4[234]+* > $L/nus_old.txt
ls -d $R/*_td1_nus_S2c_N4_s4[234]+* $R/*_td1_nus_S2n_N4_s4[234]+* > $L/nus_s2.txt
ls -d $R/*_td1_flickr_S1b_N4_s4[234]+* $R/*_td1_flickr_S1v_N4_s4[234]+* $R/*_td1_flickr_H2_s4[234]+* $R/*_td3_G0_s4[234]+* > $L/flickr_old.txt
ls -d $R/*_td1_flickr_S2c_N4_s4[234]+* $R/*_td1_flickr_S2n_N4_s4[234]+* > $L/flickr_s2.txt
wc -l $L/*.txt
pids=(); rc=0
run $L/coco_old.txt --axes plain --reference_text_cache $V/mscoco_clip_tokens & pids+=($!)
run $L/nus_old.txt --axes plain --reference_text_cache $V/nuswide_clip_tokens & pids+=($!)
run $L/flickr_old.txt --axes plain --caption_file $PWD/cache_eval/flickr25k_v4_train_plus_evaldb.jsonl \
  --reference_text_cache $PWD/cache_eval/ref_text_flickr_v4_plus_evaldb --extra_rows_from_caption_file & pids+=($!)
run $L/coco_s2.txt --axes s2 --caption_file $C/mscoco_clip_tokens_s1_s2cap/captions_s2v3.jsonl --reference_text_cache $C/mscoco_clip_tokens_s1_s2cap & pids+=($!)
run $L/nus_s2.txt --axes s2 --caption_file $C/nuswide_clip_tokens_s1_s2cap/captions_s2v3.jsonl --reference_text_cache $C/nuswide_clip_tokens_s1_s2cap & pids+=($!)
run $L/flickr_s2.txt --axes s2 --caption_file $C/flickr25k_clip_tokens_s1_s2cap/captions_s2v3.jsonl --reference_text_cache $C/flickr25k_clip_tokens_s1_s2cap \
  --extra_rows_from_caption_file & pids+=($!)
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "$(ls $O/*.json 2>/dev/null | wc -l) runs scored"
echo "run_global_stratified rc=$rc $(date '+%F %T')"
exit "$rc"
