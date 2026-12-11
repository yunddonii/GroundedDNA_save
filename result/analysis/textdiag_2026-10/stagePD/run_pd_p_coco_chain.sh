# Addendum P, MS-COCO chain (2026-10-20): full v5p generation -> caption merge (slot 2 = C_other_things, rest v3) -> s2list cache
# (PC1-PC5) -> commands -> smokes (text-OFF 1 epoch must be bit-identical to td1_coco_S2cK64G0OFF_N44_s42; text-ON 5 epochs must fill the
# eval columns and write e004) -> 9 cells (at most 2 per GPU). Stops (rc != 0) at the first failed gate; nothing is launched after it.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; F=$S/diag6/full
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh; Q=$TD/stageL/run_queue_main.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; R=/home/yschoi/GroundedDNA/result
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; CACHE=/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_s2list
t0=$(date +%s)
for i in 0 1 2 3 4 5; do
  until grep -q '^rc=' $RUNS/s2f_coco_v5p_$i.status 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 21600 ] && { echo "TIMEOUT generation shard $i"; exit 1; }; sleep 60; done
  grep -q '^rc=0' $RUNS/s2f_coco_v5p_$i.status || { echo "generation shard $i failed"; exit 1; }
done
n=$(cat $F/mscoco_s2v5p_full.shard*of6.jsonl | wc -l); echo "v5p rows: $n"; [ "$n" -eq 10000 ] || { echo "expected 10000 v5p rows"; exit 1; }
[ -s $F/mscoco_captions_s2v3_v5p_list.jsonl ] || $PY $S/diag6/merge_slot2_captions.py --dataset mscoco --version v5p --slot2_field C_other_things --scene v3 \
  --n_shards 6 --full_dir $F --out $F/mscoco_captions_s2v3_v5p_list.jsonl || { echo "merge failed"; exit 1; }
if [ ! -s $CACHE/meta.json ]; then
  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 GDNA_NUM_SEMANTIC_PARTS=5 timeout 7200 $PY $TD/stageS2/build_s2cap_cache.py --dataset mscoco \
    --captions $F/mscoco_captions_s2v3_v5p_list.jsonl --version v3v5p --suffix _s2list \
    --fields C_global,C_primary_object,C_other_things,C_activity_or_relation,C_scene_type > $S/build_s2list_coco.log 2>&1 || { echo "cache build failed"; tail -20 $S/build_s2list_coco.log; exit 1; }
fi
$PY -c "import json,sys; m=json.load(open('$CACHE/meta.json')); sys.exit(0 if m.get('positive_controls_s2cap_pass') is True else 1)" || { echo "cache positive controls not passed"; exit 1; }
$PY $S/make_cmds_p_coco.py || { echo "command build failed"; exit 1; }
mkdir -p $B/cmds_p_coco $B/cmds_p_smoke; cp $S/cmds_p_coco/*.cmd $B/cmds_p_coco/; cp $S/cmds_p_smoke/td1_coco_*.cmd $B/cmds_p_smoke/
sha256sum -c --quiet $S/SOURCE_DIGESTS_amend8.txt || { echo "source changed since the amendment-8 pin"; exit 1; }
slots() { local a=() b=() g u k; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
  if [ "$k" -eq 0 ]; then a+=($g); b+=($g); elif [ "$k" -eq 1 ]; then b+=($g); fi; done
  for g in "${a[@]}"; do echo $g; done; for g in "${b[@]}"; do echo $g; done; }
mapfile -t SL < <(slots); [ ${#SL[@]} -ge 2 ] || { sleep 600; mapfile -t SL < <(slots); }; [ ${#SL[@]} -ge 2 ] || { echo "no GPU slots for the smokes"; exit 1; }
C=$PWD/$S/cmds_p_smoke
bash $Q ${SL[0]} $B 1800 $C/td1_coco_S2listK64G0OFF_smoke_s42.cmd > $S/smoke_p_coco_off.log 2>&1 & p1=$!
bash $Q ${SL[1]} $B 3600 $C/td1_coco_S2listK64apG0_smoke5_s42.cmd > $S/smoke_p_coco_on.log 2>&1 & p2=$!
wait $p1 || { echo "OFF smoke failed"; exit 1; }; wait $p2 || { echo "ON smoke failed"; exit 1; }
grep -q "skipped due to error" $B/td1_coco_S2listK64apG0_smoke5_s42.log && { echo "ON smoke: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $B/td1_coco_S2listK64apG0_smoke5_s42.log || { echo "ON smoke: no epoch-checkpoint line"; exit 1; }
$PY - <<'PYEOF' || exit 1
import csv, glob, sys
R = "/home/yschoi/GroundedDNA/result"
def rows(tag):
    d = glob.glob(f"{R}/*_{tag}+*"); assert len(d) == 1, (tag, d); return list(csv.DictReader(open(d[0] + "/log.csv")))
new, old = rows("td1_coco_S2listK64G0OFF_smoke_s42"), rows("td1_coco_S2cK64G0OFF_N44_s42")
tr = [k for k in new[0] if k.startswith("train_")]
same = all(new[i][k] == old[i][k] for i in range(len(new)) for k in tr)
print("COCO OFF smoke rows", len(new), "train columns identical to the old OFF:", same)
on = rows("td1_coco_S2listK64apG0_smoke5_s42")
ok_on = len(on) == 5 and on[-1].get("eval_mAP_at_R", "") != ""
print("COCO ON smoke rows", len(on), "eval mAP@R", on[-1].get("eval_mAP_at_R"), "unique", on[-1].get("eval_unique_code_ratio"))
if not same:
    print("OFF NOT bit-identical: the COCO OFF cells must be run (addendum P); stopping for that decision"); sys.exit(1)
sys.exit(0 if ok_on else 1)
PYEOF
echo "COCO smokes pass $(date '+%F %T')"
cells=(); for s in 42 43 44; do for c in S2listK64apG0_N44 S2listK64apG0P_N44 S2listK64apG0_N39; do cells+=($PWD/$S/cmds_p_coco/td1_coco_${c}_s$s.cmd); done; done
t1=$(date +%s); mapfile -t SL < <(slots)
until [ ${#SL[@]} -ge 9 ]; do [ $(( $(date +%s) - t1 )) -gt 14400 ] && { echo "fewer than 9 GPU slots for 4 h"; exit 1; }; sleep 60; mapfile -t SL < <(slots); done
echo "free slots: ${SL[*]}"
for q in $(seq 0 8); do $T pdp_coco_q$q bash $PWD/$Q ${SL[$q]} $B 10800 ${cells[$q]} | head -1; sleep 20; done
echo 9 > $S/n_queues_p_coco.txt
echo "run_pd_p_coco_chain rc=0 $(date '+%F %T')"; exit 0
