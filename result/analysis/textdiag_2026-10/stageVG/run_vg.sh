#!/usr/bin/env bash
# VG: 24 CPU scorer calls on 18 existing validation checkpoints (2026-11-05; decision_validation_gaps_20261105; PREREGISTRATION.md here). Exits with the failing status.
#   run_vg.sh preflight   pins, 18 input digests, no earlier output, /home above 4100 MiB
#   run_vg.sh all         preflight -> V1 (9), V2 (6), V3 (9), at most 12 at once, 4 threads each, GPU hidden -> counts -> summarize_vg.py. One pass, no retry. 60-minute bound.
# No training, no GPU, no official test, no refit, no stageT access. New outputs only under stageVG/out; nothing moved, deleted or overwritten.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python; C=/home/yschoi/gdna_cache_dense; O=$TD/stageVG; K=$O; mkdir -p $O/out
REPLY=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt; STATE=$TD/STATE.md
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
note() { local now; now=$(date '+%Y-%m-%d %H:%M KST'); printf '\n=== %s — [status only, no scientific claim] stageVG: %s ===\n' "$now" "$1" >> $REPLY; printf '%s\n' "- $now: stageVG: $1" >> $STATE; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
# one call: not started past the bound or at the /home floor; each call records its own status once
job() { local k=$1 g=$2 s=$3 d=$4 o n r left fm; left=$(( T0 + 3600 - $(date +%s) )); fm=$(( $(df -k --output=avail /home | tail -1) / 1024 ))
  if [ "$left" -le 0 ]; then echo "124|$k|$g|$s|not started: past the 60-minute bound" >> $O/out/exit_status.txt; return 1; fi
  if [ "$fm" -le 4100 ]; then echo "75|$k|$g|$s|not started: /home $fm MiB" >> $O/out/exit_status.txt; return 1; fi
  case $k in
    V1) o=$O/out/collision; n=${g}_s$s; mkdir -p $o; timeout --kill-after=30 "$left" nice -n 10 $ENVR $PY stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1; r=$?;;
    V2) o=$O/out/mideval; n=${g}_OFF_s$s; mkdir -p $o; timeout --kill-after=30 "$left" nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1; r=$?;;
    V3) o=$O/out/decoding_off; n=${g}_OFF_s$s; mkdir -p $o; cfg ${g%%_*}; echo "[hash] PYTHONHASHSEED=0" > "$o/$n.log"
      timeout --kill-after=30 "$left" nice -n 10 env PYTHONHASHSEED=0 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir "$d" --caption_file $REF/$CAPF --out "$o/$n.json" >> "$o/$n.log" 2>&1; r=$?;;
    *) r=2;;
  esac
  echo "$r|$k|$g|$s|$(date '+%F %T')" >> $O/out/exit_status.txt; return $r; }
export -f job cfg; export PY C O ENVR TD
pf() { ( cd $K && sha256sum -c --quiet PINS.txt ) || { echo "pins broken"; return 1; }
  [ ! -e $O/out/exit_status.txt ] || { echo "earlier stageVG output exists"; return 1; }
  [ "$(find $O/out -name '*.json' | wc -l)" -eq 0 ] || { echo "earlier stageVG json exists"; return 1; }
  env -u PYTHONPATH $PY $O/summarize_vg.py --check-inputs || { echo "input digests differ"; return 1; }
  fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -gt 4100 ] || { echo "/home $fm MiB <= 4100"; return 1; }
  echo "preflight ok: 24 jobs, /home free $fm MiB"; }
rc=0
case ${1:-} in
preflight) pf || rc=1;;
all)
  pf || { note "preflight failed; nothing started"; exit 1; }
  export T0=$(date +%s); note "24 CPU scorer calls started"
  xargs -P 12 -L 1 bash -c 'job "$0" "$1" "$2" "$3"' < $O/jobs.txt || rc=1
  n1=$(ls $O/out/collision/*.json 2>/dev/null | wc -l); n2=$(ls $O/out/mideval/*.json 2>/dev/null | wc -l); n3=$(ls $O/out/decoding_off/*.json 2>/dev/null | wc -l); echo "outputs: V1 $n1 of 9, V2 $n2 of 6, V3 $n3 of 9"; [ "$n1" -eq 9 ] && [ "$n2" -eq 6 ] && [ "$n3" -eq 9 ] || rc=1
  n=$(wc -l < $O/out/exit_status.txt); z=$(grep -c '^0|' $O/out/exit_status.txt); echo "exit statuses: $z zero of $n recorded (24 expected)"; [ "$n" -eq 24 ] && [ "$z" -eq 24 ] || rc=1
  env -u PYTHONPATH $PY $O/summarize_vg.py || rc=1
  note "runner finished rc=$rc in $(( $(date +%s) - T0 )) s; summary stageVG/SUMMARY_VG.md; log /data/yschoi/gdna_p3exec_authority/runs/vg_cells.log";;
*) echo "usage: run_vg.sh preflight | all"; exit 2;;
esac
echo "run_vg ${1:-} rc=$rc $(date '+%F %T')"; exit "$rc"
