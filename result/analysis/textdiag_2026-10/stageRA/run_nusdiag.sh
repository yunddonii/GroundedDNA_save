#!/usr/bin/env bash
# NUS retrieval diagnosis (2026-11-01): RAW (PASS) and BIOG val mAP@R with the current offline_mideval on B0 N4, v6 e004 and v6 e009 (seeds 42-44),
# through g6c_hq.py --current (no patch; records codewords per codon); existing outputs are reused; CPU; "N of N".
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; O=stageRA/nusdiag; mkdir -p $O
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
: > $O/jobs.txt
for s in 42 43 44; do
  b=$(ls -d $R/*td1_nus_B0_s${s}+bs*); v=$(ls -d $R/*td1_nus_V6fK64apG0PS_N9_s${s}+bs*)
  for m in PASS BIOG; do echo "B0N4 $s $b $m" >> $O/jobs.txt; echo "v6e004 $s $v/epoch_ckpt/e004 $m" >> $O/jobs.txt; done
  echo "v6e009 $s $v/epoch_ckpt/e009 PASS" >> $O/jobs.txt
done
one() { local lab=$1 s=$2 d=$3 m=$4 n=$1_s$2_$4; [ -s $O/$n.json ] && return 0
  timeout 5400 nice -n 10 $ENVR $PY stageRA/g6c_hq.py score --current --merge_out $O/$n.merge.json -- stageRA/postbio_score.py --mode $m -- \
    stagePD/offline_mideval.py --result_dir $d --out $O/$n.json > $O/$n.log 2>&1; }
export -f one; export PY O ENVR
xargs -P 8 -L 1 bash -c 'one "$0" "$1" "$2" "$3"' < $O/jobs.txt; rc=$?
n=$(ls $O/*_s4[234]_{PASS,BIOG}.json 2>/dev/null | wc -l); echo "scored $n of 15"; [ "$n" -eq 15 ] || rc=1
echo "nusdiag rc=$rc $(date '+%F %T')"; exit "$rc"
