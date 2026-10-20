#!/usr/bin/env bash
# S2 v5/v6 pilot (amendments 6-7). Usage: run_s2v5_pilot.sh [v5|v6]. Waits (bounded) for a GPU with fewer than two compute
# processes (user rule: at most two experiments per GPU), then generates the 500-row pilot for the three datasets on that GPU
# (tools/qwen3_s2_axes_v5.py, the requested prompt version) and runs validate_pilot_v5.py on each. Exit 1 on any failure.
set -u
VER=${1:-v5}; N=${VER#v}
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stageS2; O=/home/yschoi/gdna_textdiag/cache_eval/s2_pilot5
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; mkdir -p $O
t0=$(date +%s); g=""
while [ -z "$g" ]; do
  for i in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $i)
    k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u"); [ "$k" -lt 2 ] && { g=$i; break; }; done
  [ -n "$g" ] && break
  [ $(( $(date +%s) - t0 )) -gt 18000 ] && { echo "TIMEOUT waiting for a GPU slot"; exit 1; }; sleep 60
done
echo "GPU $g free slot at $(date '+%F %T'); version $VER"
rc=0
for ds in flickr25k nuswide mscoco; do
  timeout 3600 env -u PYTHONPATH CUDA_VISIBLE_DEVICES=$g $PY tools/qwen3_s2_axes_v5.py --dataset $ds --split pilot --version $VER --out_dir $O \
    > $S/pilot${N}_gen_$ds.log 2>&1 || { echo "generation $ds failed"; rc=1; continue; }
  timeout 1800 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 $PY $S/validate_pilot_v5.py --dataset $ds \
    --pilot $O/${ds}_s2${VER}_pilot.shard0of1.jsonl --out $S/pilot${N}_$ds.json > $S/pilot${N}_$ds.log 2>&1 || { echo "validation $ds failed"; rc=1; }
  echo "$ds: $(grep pass_all $S/pilot${N}_$ds.log) $(date '+%F %T')"
done
echo "run_s2v5_pilot $VER rc=$rc $(date '+%F %T')"
exit "$rc"
