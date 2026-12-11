#!/usr/bin/env bash
# Addendum DV, arm DV-TV chain (2026-10-28; lambda_TV 0.2 recorded in the prereg before this chain): pin amend15 + snapshot ra_20261028 ->
# disk guard (>= 32 GB: 20 GB after the AA2-DV cells still running (~5 GB), this smoke (1.4 GB) and 3 COCO cells (5.4 GB)) -> 5-epoch smoke
# (s42) on one free GPU -> smoke checks (args: DV flags + lambda_text_preq_contrastive 0.2 + skip_global; finite train losses; the t<->v loss
# column > 0 at every epoch; eval at e004; epoch-4 checkpoint; no skipped mid-eval) -> 3 cells (vdvtv_q0..2; run_lr_queue.sh deletes each
# finished cell's best copy) -> n_queues_vdvtv.txt. Stops at the first failed step; every wait is bounded. The post (post_vdvtv.sh) is separate.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds_dvtv; Q=$PWD/$TD/stageL/run_queue_main.sh; LQ=$PWD/$V/run_lr_queue.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
SNAP=/home/yschoi/gdna_textdiag_snap/ra_20261028; PL=$B/pruned_best_checkpoints_20261028_dv.txt
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend15.txt || { echo "source changed since the amendment-15 pin"; exit 1; }
for f in model_siglip2.py loss_siglip2.py config.py train_siglip2.py; do cmp -s $f $SNAP/$f || { echo "snapshot differs: $f"; exit 1; }; done
grep -q '"lambda_tv": 0.2' $C/LAMBDA_TV.json || { echo "LAMBDA_TV.json is not 0.2"; exit 1; }
echo "pin amend15 holds; snapshot matches; lambda_TV 0.2"
guard() { local fk; fk=$(df -k --output=avail /home | tail -1)
  [ "$fk" -ge $(($1 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB free < $1 GB; stopping"; exit 1; }
  echo "disk: $((fk / 1024 / 1024)) GB free (guard $1 GB) $(date '+%F %T')"; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
waitg() { local t; t=$(date +%s); mapfile -t G < <(freeg)
  until [ ${#G[@]} -ge $1 ]; do [ $(( $(date +%s) - t )) -gt 7200 ] && { echo "$1 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done; }
guard 32
waitg 1
mkdir -p $B/cmds_dvtv; cp $C/*.cmd $C/LAMBDA_TV.json $B/cmds_dvtv/
t=td1_coco_V6c1fK64apG0PSDVTV_smoke5_s42
bash $Q ${G[0]} $B 3600 $C/$t.cmd > $V/gate_vdvtv_smoke.log 2>&1 || { echo "DV-TV smoke cell failed"; exit 1; }
grep -q "skipped due to error" $B/$t.log && { echo "$t: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $B/$t.log || { echo "$t: no epoch-4 checkpoint line"; exit 1; }
env -u PYTHONPATH $PY - "$B" <<'PYEOF' || exit 1
import csv, math, sys
B = sys.argv[1]
runs = {tuple(l.split()[:3]): l.split()[3] for l in open(B + "/eval_runs.txt") if len(l.split()) == 4}
d = runs[("coco", "V6c1fK64apG0PSDVTV_smoke5", "42")]
a = {}
for l in open(d + "/args.txt").read().splitlines():
    k = l.split("-", 1)[0]
    a[k] = l[len(k):].strip("-") if k else None
want = {"routing_key_source": "packed_dense", "patch_value_source": "dense", "routing_space": "adapted", "lambda_text_preq_contrastive": "0.2",
        "text_preq_contrastive_skip_global": "True", "text_preq_contrastive_tau": "0.07", "hash_target_mode": "siglip_cos", "use_gumbel_softmax": "False",
        "num_semantic_parts": "5", "num_codebooks": "5", "free_router": "anchors"}
bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
rows = {int(r["epoch"]): r for r in csv.DictReader(open(d + "/log.csv"))}
nonfin = [(e, k) for e, r in rows.items() for k, v in r.items() if k.startswith("train_") and v not in ("", None) and not math.isfinite(float(v))]
tv = {e: r.get("train_loss_text_preq_contrastive") for e, r in rows.items()}
tv_ok = all(v not in (None, "") and float(v) > 0 for v in tv.values())
ev = rows.get(4, {}).get("eval_mAP_at_R", "")
good = not bad and not nonfin and tv_ok and ev not in ("", None) and max(rows) >= 4
print(f"DV-TV smoke: args mismatches {bad}; epochs {sorted(rows)}; non-finite train {nonfin[:3]}; t<->v loss by epoch "
      f"{ {e: (round(float(v), 4) if v not in (None, '') else v) for e, v in tv.items()} }; eval e004 mAP@R {ev} -> {good}")
sys.exit(0 if good else 1)
PYEOF
echo "smoke passed $(date '+%F %T')"
guard 27
waitg 3
for i in 0 1 2; do s=$((42 + i)); f=$C/td1_coco_V6c1fK64apG0PSDVTV_N44_s$s.cmd; [ -s $f ] || { echo "missing $f"; exit 1; }
  $T vdvtv_q$i env PRUNE_LOG=$PL bash $LQ ${G[$i]} 10800 $f | head -1; done
echo 3 > $V/n_queues_vdvtv.txt
echo "launched 3 DV-TV cells $(date '+%F %T')"
