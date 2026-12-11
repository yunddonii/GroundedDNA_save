#!/usr/bin/env bash
# GLOBAL-DNA (2026-11-02; decision_global_dna_stage_20261102.txt). Fixed setting: 200 steps, batch 64, Adam 1e-4, wd 0, tau .3; last step only.
#   run_gd.sh cells "42"        : train the 3 seed-42 cells (one idle GPU each) -> eval (CPU): eval_gd half B + offline_mideval / codon_word_decoding
#                                 (postbio BIOG) + codon_distance_sharing + collision_decomp -> "N of N" -> summarize_gd.py
#   run_gd.sh all               : cells 42; if summarize_gd.py's seed-42 gate passes on all 3 datasets, cells "43 44" and the 3-seed summary.
# Exits with the failing status. Never touches the official test, terminal files or pins.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense
O=$TD/stageGD; CK=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageGD_global_dna_20261102/ckpt; mkdir -p $O/out/{train,evalB,mideval,decoding,near/gstrat,collision} $CK
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
par() { case $1 in
  coco) echo "$R/261031+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s$2+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e044";;
  nus) echo "$R/261022+nuswide_setting1_td1_nus_V6fK64apG0PS_N9_s$2+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e009";;
  flickr25k) echo "$R/261022+flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9_s$2+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e009";; esac; }
grp() { case $1 in coco) echo coco_T10W15;; nus) echo nus_base;; flickr25k) echo flickr25k_base;; esac; }
cand() { local p; p=$(par $1 $2); echo "$CK/$(basename $(dirname $(dirname $p)))+GD/epoch_ckpt/$(basename $p)"; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
score() { local ds=$1 s=$2 k=$3 d n P; d=$(cand $ds $s); n=$(grp $ds)_s$s; P=$(par $ds $s); cfg $ds; [ -s $O/out/$k/$n.json ] && return 0
  case $k in
    evalB) timeout 5400 nice -n 10 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 GDNA_NUM_SEMANTIC_PARTS=5 $PY $O/eval_gd.py --parent $P --cand $d --ids_json stageRA/rcp/out/${ds}_s$s.json --out $O/out/evalB/$n.json > $O/out/evalB/$n.log 2>&1;;
    mideval) timeout 7200 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $O/out/mideval/$n.json > $O/out/mideval/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $O/out/decoding/$n.json > $O/out/decoding/$n.log 2>&1;;
    near) timeout 3600 nice -n 10 $ENVR $PY stageRA/codon_distance_sharing.py --dist_out $O/out/near/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $O/out/near/gstrat/$n.json > $O/out/near/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $PY stageRA/collision_decomp.py --result_dir $d --out $O/out/collision/$n.json > $O/out/collision/$n.log 2>&1;;
  esac; }
export -f par grp cand cfg score; export PY R C O CK ENVR
cells() { local seeds="$1" rc=0 jobs=() pids=() i=0 ds s G
  fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((20 * 1024 * 1024)) ] || { echo "disk guard: < 20 GB free"; return 1; }
  mapfile -t G < <(freeg); local need=$(( 3 * $(echo $seeds | wc -w) )); [ ${#G[@]} -ge 1 ] || { echo "no idle GPU"; return 1; }
  for s in $seeds; do for ds in coco nus flickr25k; do
    d=$(cand $ds $s); [ -s $d/model_state_dict.pth ] && { echo "exists: $d"; continue; }
    g=${G[$(( i % ${#G[@]} ))]}; i=$((i + 1))
    timeout 1800 env -u PYTHONPATH CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=8 GDNA_NUM_SEMANTIC_PARTS=5 $PY $O/global_dna.py train --result_dir $(par $ds $s) \
      --out_dir $d --ids_json stageRA/rcp/out/${ds}_s$s.json --steps 200 --bs 64 --lr 1e-4 --tau 0.3 --seed $s > $O/out/train/$(grp $ds)_s$s.log 2>&1 & pids+=($!)
  done; done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  local nt=0; for s in $seeds; do for ds in coco nus flickr25k; do [ -s $(cand $ds $s)/model_state_dict.pth ] && [ -s $(cand $ds $s)/global_dna_train.json ] && nt=$((nt + 1)); done; done
  echo "trained: $nt of $need"; [ $nt -eq $need ] || return 1
  : > $O/jobs_$(echo $seeds | tr ' ' _).txt
  for s in $seeds; do for ds in coco nus flickr25k; do for k in evalB mideval decoding near collision; do echo "$ds $s $k" >> $O/jobs_$(echo $seeds | tr ' ' _).txt; done; done; done
  xargs -P 15 -L 1 bash -c 'score "$0" "$1" "$2"' < $O/jobs_$(echo $seeds | tr ' ' _).txt || rc=1
  for k in evalB mideval decoding near collision; do local n=0; for s in $seeds; do for ds in coco nus flickr25k; do [ -s $O/out/$k/$(grp $ds)_s$s.json ] && n=$((n + 1)); done; done
    echo "scored $k: $n of $need"; [ $n -eq $need ] || rc=1; done
  return $rc; }
rc=0
case ${1:-} in
cells) cells "${2:?seeds}" || rc=1; env -u PYTHONPATH $PY $O/summarize_gd.py --seeds ${2} || rc=1;;
all)
  cells "42" || { echo "seed-42 cells incomplete"; echo "run_gd all rc=1 $(date '+%F %T')"; exit 1; }
  env -u PYTHONPATH $PY $O/summarize_gd.py --seeds 42 --gate; g=$?
  if [ $g -eq 0 ]; then echo "seed-42 gate PASS on 3 / 3 -> seeds 43 44"; cells "43 44" || rc=1; env -u PYTHONPATH $PY $O/summarize_gd.py --seeds 42 43 44 || rc=1
  elif [ $g -eq 3 ]; then echo "seed-42 gate FAIL -> no expansion (report)"; else echo "seed-42 summary error rc=$g"; rc=1; fi;;
*) echo "usage: run_gd.sh cells \"42\" | all"; exit 2;;
esac
echo "run_gd $1 rc=$rc $(date '+%F %T')"; exit "$rc"
