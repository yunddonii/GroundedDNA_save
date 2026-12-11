# Step 0 probes: one GPU per worker, jobs split round-robin. Exits with the worst rc.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
D=result/analysis/textdiag_2026-10/stagePD/diag8; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
G=${1:?gpu}; W=${2:?worker}; NW=${3:?nworkers}; rc=0
awk -v w=$W -v n=$NW 'NR % n == w' $D/jobs.txt | while IFS='|' read -r name rd eps; do
  [ -s $D/out/$name.json ] && continue
  env -u PYTHONPATH CUDA_VISIBLE_DEVICES=$G GDNA_NUM_SEMANTIC_PARTS=5 timeout 3600 $PY $D/grad_share_probe.py --run "$rd" --epochs $eps --batches 10 --out $D/out/$name.json > $D/out/$name.log 2>&1 || { echo "failed $name"; rc=1; }
done
n=$(ls $D/out/*.json 2>/dev/null | wc -l); echo "worker $W done; json files so far $n"; exit $rc
