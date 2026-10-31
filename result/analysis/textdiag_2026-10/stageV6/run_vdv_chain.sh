#!/usr/bin/env bash
# Addendum DV chain (2026-10-28, dense slot values on the v6 COCO recipe): pin amend15 must hold and match snapshot ra_20261028 -> disk guard
# (>= 23 GB: 20 GB after the two smokes) -> 5-epoch smokes DV and AA2-DV (s42) on 2 free GPUs -> smoke checks (flags in args.txt, finite train
# losses, eval at e004, epoch-4 checkpoint, no skipped mid-eval) -> batch 1: DV N44 s42-44 (3 queues of 1; run_lr_queue.sh deletes each finished
# cell's best copy) -> wait -> disk guard (>= 26 GB = 20 GB after 3 COCO cells) -> batch 2: AA2-DV N44 s42-44 -> n_queues_vdv.txt.
# Two batches of 3 because of the disk (user decision 2026-10-28). Stops at the first failed step; every wait is bounded. The post is separate.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds_dv; Q=$PWD/$TD/stageL/run_queue_main.sh; LQ=$PWD/$V/run_lr_queue.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
SNAP=/home/yschoi/gdna_textdiag_snap/ra_20261028; PL=$B/pruned_best_checkpoints_20261028_dv.txt
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend15.txt || { echo "source changed since the amendment-15 pin"; exit 1; }
for f in model_siglip2.py loss_siglip2.py config.py train_siglip2.py; do cmp -s $f $SNAP/$f || { echo "snapshot differs: $f"; exit 1; }; done
echo "pin amend15: $(wc -l < $V/SOURCE_DIGESTS_amend15.txt) files hold; snapshot $SNAP matches"
guard() { local fk; fk=$(df -k --output=avail /home | tail -1)
  [ "$fk" -ge $(($1 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB free < $1 GB; stopping"; exit 1; }
  echo "disk: $((fk / 1024 / 1024)) GB free (guard $1 GB) $(date '+%F %T')"; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
waitg() { local t; t=$(date +%s); mapfile -t G < <(freeg)
  until [ ${#G[@]} -ge $1 ]; do [ $(( $(date +%s) - t )) -gt 7200 ] && { echo "$1 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done; }
guard 23
waitg 2
mkdir -p $B/cmds_dv; cp $C/*.cmd $B/cmds_dv/
bash $Q ${G[0]} $B 3600 $C/td1_coco_V6c1fK64apG0PSDV_smoke5_s42.cmd > $V/gate_vdv_smoke_dv.log 2>&1 & p1=$!
bash $Q ${G[1]} $B 3600 $C/td1_coco_V6c1fK64apG0PSAe15DV_smoke5_s42.cmd > $V/gate_vdv_smoke_aa2dv.log 2>&1 & p2=$!
wait $p1 || { echo "DV smoke cell failed"; exit 1; }; wait $p2 || { echo "AA2-DV smoke cell failed"; exit 1; }
for t in td1_coco_V6c1fK64apG0PSDV_smoke5_s42 td1_coco_V6c1fK64apG0PSAe15DV_smoke5_s42; do
  grep -q "skipped due to error" $B/$t.log && { echo "$t: a mid-eval was skipped due to an error"; exit 1; }
  grep -q "\[epoch-ckpt\] epoch 4" $B/$t.log || { echo "$t: no epoch-4 checkpoint line"; exit 1; }
done
env -u PYTHONPATH $PY - "$B" <<'PYEOF' || exit 1
import csv, math, sys
B = sys.argv[1]
runs = {tuple(l.split()[:3]): l.split()[3] for l in open(B + "/eval_runs.txt") if len(l.split()) == 4}
WANT = {"V6c1fK64apG0PSDV_smoke5": {"routing_key_source": "packed_dense", "patch_value_source": "dense", "routing_space": "adapted"},
        "V6c1fK64apG0PSAe15DV_smoke5": {"routing_key_source": "packed_residual", "patch_value_source": "dense", "routing_space": "clip_dense",
                                        "sinkhorn_epsilon_init": "0.15", "sinkhorn_epsilon_final": "0.015"}}
COMMON = {"hash_target_mode": "siglip_cos", "use_gumbel_softmax": "False", "num_semantic_parts": "5", "num_codebooks": "5",
          "free_router": "anchors", "lambda_text_preq_contrastive": "0.0"}
ok = True
for arm, want in WANT.items():
    d = runs[("coco", arm, "42")]
    a = {}
    for l in open(d + "/args.txt").read().splitlines():
        k = l.split("-", 1)[0]
        a[k] = l[len(k):].strip("-") if k else None
    bad = {k: (a.get(k), v) for k, v in {**COMMON, **want}.items() if a.get(k) != v}
    rows = {int(r["epoch"]): r for r in csv.DictReader(open(d + "/log.csv"))}
    nonfin = [(e, k) for e, r in rows.items() for k, v in r.items() if k.startswith("train_") and v not in ("", None) and not math.isfinite(float(v))]
    ev = rows.get(4, {}).get("eval_mAP_at_R", "")
    good = not bad and not nonfin and ev not in ("", None) and max(rows) >= 4
    print(f"{arm}: args mismatches {bad}; epochs {sorted(rows)}; non-finite train {nonfin[:3]}; eval e004 mAP@R {ev} -> {good}")
    ok &= good
sys.exit(0 if ok else 1)
PYEOF
echo "smokes passed $(date '+%F %T')"
guard 20
waitg 3
for i in 0 1 2; do s=$((42 + i)); f=$C/td1_coco_V6c1fK64apG0PSDV_N44_s$s.cmd; [ -s $f ] || { echo "missing $f"; exit 1; }
  $T vdv_q$i env PRUNE_LOG=$PL bash $LQ ${G[$i]} 10800 $f | head -1; done
t1=$(date +%s)
for i in 0 1 2; do
  until grep -q '^rc=' $RUNS/vdv_q$i.status 2>/dev/null; do [ $(( $(date +%s) - t1 )) -gt 14400 ] && { echo "TIMEOUT vdv_q$i"; exit 1; }; sleep 60; done
  grep -q '^rc=0' $RUNS/vdv_q$i.status || { echo "vdv_q$i rc != 0; batch 2 not launched"; exit 1; }
done
echo "batch 1 (DV) finished $(date '+%F %T')"
guard 26
waitg 3
for i in 0 1 2; do s=$((42 + i)); f=$C/td1_coco_V6c1fK64apG0PSAe15DV_N44_s$s.cmd; [ -s $f ] || { echo "missing $f"; exit 1; }
  $T vdv_q$((i + 3)) env PRUNE_LOG=$PL bash $LQ ${G[$i]} 10800 $f | head -1; done
echo 6 > $V/n_queues_vdv.txt
echo "launched batch 2 (AA2-DV) $(date '+%F %T')"
