#!/usr/bin/env bash
# S2 chain (rules: stageS2/PREREGISTRATION.md, amendments 3-4). Every wait is bounded; exit 1 on any failure.
#  1. wait for s2_post_full (the v3 caches <S1 cache>_s2cap, their whitening and positive controls)
#  2. per dataset: strip colour from the full v3 captions (strip_colour.py) and build <S1 cache>_s2capn
#  3. check both caches' positive controls for all three datasets
#  4. one-cell smoke per arm (Flickr seed 42, N4) on idle GPUs; check rc and the recorded cache / whitening paths
#  5. wait until the S1v queues have released the GPUs, then launch the 36 cells in 12 queues (two per GPU)
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stageS2; O=/home/yschoi/gdna_textdiag/cache_eval/s2_full
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009
Q=$TD/stageL/run_queue_main.sh; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh; C=$PWD/$S/cmds
mkdir -p $B/cmds; cp $S/PREREGISTRATION.md $B/; cp $S/cmds/*.cmd $B/cmds/
wait_status() {  # $1 = run name, $2 = max seconds; returns 0 only on rc=0
  local t0; t0=$(date +%s)
  until grep -q '^rc=' "$RUNS/$1.status" 2>/dev/null; do
    [ $(( $(date +%s) - t0 )) -gt "$2" ] && { echo "TIMEOUT waiting for $1"; return 1; }
    sleep 30
  done
  grep -q '^rc=0' "$RUNS/$1.status"
}
wait_status s2_post_full 21600 || { echo "s2_post_full failed"; exit 1; }
for ds in flickr25k nuswide mscoco; do
  $PY $S/strip_colour.py --inp $O/${ds}_s2v3_full.shard0of1.jsonl --out $O/${ds}_s2v3nc_full.jsonl --report $S/strip_full_$ds.json > $S/strip_full_$ds.log 2>&1 \
    || { echo "strip $ds failed"; exit 1; }
  env -u PYTHONPATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 GDNA_NUM_SEMANTIC_PARTS=5 $PY $S/build_s2cap_cache.py --dataset $ds \
    --captions $O/${ds}_s2v3nc_full.jsonl --version v3nc --suffix _s2capn > $S/build_s2capn_$ds.log 2>&1 || { echo "build s2capn $ds failed"; exit 1; }
done
$PY - <<'PYEOF' || { echo "cache positive controls not all true"; exit 1; }
import json, sys
bad = []
for ds in ("flickr25k", "nuswide", "mscoco"):
    for suf in ("_s2cap", "_s2capn"):
        m = json.load(open(f"/home/yschoi/gdna_cache_dense/{ds}_clip_tokens_s1{suf}/meta.json"))
        if m.get("positive_controls_s2cap_pass") is not True:
            bad.append(ds + suf)
print("cache positive controls:", "all pass" if not bad else bad)
sys.exit(1 if bad else 0)
PYEOF
pick_gpu() {  # an index with fewer than two compute processes
  for g in 0 1 2 3 4 5; do
    u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
    k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
    [ "$k" -lt 2 ] && { echo $g; return 0; }
  done
  return 1
}
g1=$(pick_gpu) || { echo "no GPU for smoke"; exit 1; }
bash $Q $g1 $B 2400 $C/td1_flickr_S2c_N4_s42.cmd > $S/smoke_S2c.log 2>&1 & p1=$!
sleep 60
g2=$(pick_gpu) || { echo "no GPU for smoke"; exit 1; }
bash $Q $g2 $B 2400 $C/td1_flickr_S2n_N4_s42.cmd > $S/smoke_S2n.log 2>&1 & p2=$!
wait $p1 || { echo "smoke S2c failed"; exit 1; }
wait $p2 || { echo "smoke S2n failed"; exit 1; }
for arm in S2c S2n; do
  suf=$([ $arm = S2c ] && echo _s2cap || echo _s2capn)
  d=$(ls -d /home/yschoi/GroundedDNA/result/*td1_flickr_${arm}_N4_s42+* | head -1)
  grep -q "^siglip2_feature_cache_dir-*/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1${suf}$" $d/args.txt || { echo "smoke $arm cache path wrong"; exit 1; }
  grep -q "^text_whiten_npz-*/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1${suf}/text_whiten${suf}_optTrain_localOnly.npz$" $d/args.txt || { echo "smoke $arm whitening wrong"; exit 1; }
  grep -q "^hash_target_mode-*siglip_cos$" $d/args.txt && grep -q "^use_gumbel_softmax-*False$" $d/args.txt || { echo "smoke $arm invariants wrong"; exit 1; }
done
echo "smokes pass $(date '+%F %T')"
for q in s1v_qA0 s1v_qA1 s1v_qA2 s1v_qA3 s1v_qA4 s1v_qA5; do wait_status $q 14400 || echo "WARN $q not rc=0"; done
coco=(); rest=()
for arm in S2c S2n; do for N in 39 44; do for s in 42 43 44; do coco+=($C/td1_coco_${arm}_N${N}_s${s}.cmd); done; done; done
for arm in S2c S2n; do for ds in nus flickr; do for N in 4 9; do for s in 42 43 44; do
  [ "$ds" = flickr ] && [ $N = 4 ] && [ $s = 42 ] && continue
  rest+=($C/td1_${ds}_${arm}_N${N}_s${s}.cmd); done; done; done; done
echo "coco ${#coco[@]} rest ${#rest[@]}"
for g in 0 1 2 3 4 5; do
  qa=(${coco[$g]}); qb=(${coco[$((g + 6))]})
  for k in $(seq 0 21); do [ $((k % 6)) -eq $g ] && { [ $(( (k / 6) % 2 )) -eq 0 ] && qa+=(${rest[$k]}) || qb+=(${rest[$k]}); }; done
  $T s2_qA$g bash $PWD/$Q $g $B 7200 "${qa[@]}" | head -1
  $T s2_qB$g bash $PWD/$Q $g $B 7200 "${qb[@]}" | head -1
done
echo "run_s2_chain rc=0 $(date '+%F %T')"
exit 0
