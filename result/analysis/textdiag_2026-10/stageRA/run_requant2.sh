#!/usr/bin/env bash
# Addendum G6b (2026-10-31; from run_requant.sh): fit requant2.py on the 9 v6 base finals (opt_train only) in the vis and hyb spaces, plus the word
# space on seed 42 as the control (must reproduce the G6 MAJ / BIJ tables exactly); score vis / hyb x MAJ / BIJ with offline_mideval, codon_word_decoding
# and global_stratified on the global-first DNA; CPU; "N of N"; exits with the failing status.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; C=/home/yschoi/gdna_cache_dense; O=stageRA/requant2; mkdir -p $O
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
build() { local ds=$1 s=$2 d=$3 sp=$4; cfg $ds; [ -s $O/${sp}_${ds}_base_s$s.pkl ] && return 0
  timeout 3600 env -u PYTHONPATH OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/requant2.py build --space $sp --result_dir $d \
    --caption_file $REF/$CAPF --slot2_field $FIELD --out $O/${sp}_${ds}_base_s$s.pkl > $O/build_${sp}_${ds}_s$s.log 2>&1; }
one() { local ds=$1 s=$2 d=$3 sp=$4 v=$5 k=$6 o n; cfg $ds; o=$O/out/${sp}_$v/$k; mkdir -p $o; n=${ds}_base_s$s; [ -s $o/$n.json ] && return 0
  local W="$PY stageRA/requant2.py score --fit $O/${sp}_$n.pkl --variant $v --"
  case $k in
    mideval) timeout 7200 nice -n 10 $ENVR $W stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $W stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    gstrat) timeout 3600 nice -n 10 $ENVR $W precheck/global_stratified.py --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
export -f cfg build one; export PY C ENVR O
rc=0
: > $O/builds.txt; while read -r ds s d; do for sp in vis hyb; do echo "$ds $s $d $sp" >> $O/builds.txt; done; [ "$s" = 42 ] && echo "$ds $s $d word" >> $O/builds.txt; done < stageRA/codonmap/runs.txt
xargs -P 6 -L 1 bash -c 'build "$0" "$1" "$2" "$3"' < $O/builds.txt || rc=1
nf=$(ls $O/{vis,hyb}_*_base_s4[234].pkl 2>/dev/null | wc -l); echo "fits: $nf of 18"; [ "$nf" -eq 18 ] || rc=1
env -u PYTHONPATH $PY - <<'PYEOF' || { echo "CONTROL FAILED: word-space refit differs from G6"; rc=1; }
import pickle, numpy as np, sys
ok = True
for ds in ("coco", "nus", "flickr25k"):
    a = pickle.load(open(f"stageRA/requant/{ds}_base_s42.pkl", "rb")); b = pickle.load(open(f"stageRA/requant2/word_{ds}_base_s42.pkl", "rb"))
    for s in a["slots"]:
        same = all(np.array_equal(a["slots"][s][k], b["slots"][s][k]) for k in ("MAJ", "BIJ"))
        same = same and np.array_equal(a["slots"][s]["kmeans"].cluster_centers_, b["slots"][s]["kmeans"].cluster_centers_)
        ok = ok and same; print(f"control {ds} slot {s}: MAJ / BIJ / centres identical to G6: {same}")
sys.exit(0 if ok else 1)
PYEOF
: > $O/jobs.txt; while read -r ds s d; do for sp in vis hyb; do for v in MAJ BIJ; do for k in mideval decoding gstrat; do echo "$ds $s $d $sp $v $k" >> $O/jobs.txt; done; done; done; done < stageRA/codonmap/runs.txt
xargs -P 12 -L 1 bash -c 'one "$0" "$1" "$2" "$3" "$4" "$5"' < $O/jobs.txt || rc=1
n=$(ls $O/out/*/*/*_base_s4[234].json 2>/dev/null | wc -l); f=$(grep -L "re-quantised [1-9]" $O/out/*/*/*.log 2>/dev/null | wc -l)
echo "scored $n of 108; logs where re-quantisation never applied: $f"; [ "$n" -eq 108 ] && [ "$f" -eq 0 ] || rc=1
echo "run_requant2 rc=$rc $(date '+%F %T')"; exit "$rc"
