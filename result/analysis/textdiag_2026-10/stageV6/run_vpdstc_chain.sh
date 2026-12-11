#!/usr/bin/env bash
# Addendum PDSTC chain (2026-10-29): pin amend19 (no source change) -> one 5-epoch smoke on a free GPU -> checks (args incl. PDS flags + centered
# tau + invariants, finite, kept fraction in (0,1), e004 eval, epoch-4 checkpoint, no skipped mid-eval) -> smoke weights deleted (recorded)
# -> disk guard -> 3 cells (tmux vpdstc_q0..2, two per GPU allowed, never next to a sparse-OT process). Every wait bounded; exits non-zero on failure.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds_pdstc; Q=$PWD/$TD/stageL/run_queue_main.sh; LQ=$PWD/$V/run_lr_queue.sh
T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh; B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; PL=$B/pruned_best_checkpoints_20261029_pdstc.txt
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend19.txt || { echo "source changed since the amendment-19 pin"; exit 1; }
echo "pin amend19 holds: $(wc -l < $V/SOURCE_DIGESTS_amend19.txt) files"
fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((22 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB < 22 GB"; exit 1; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
waitg() { local t; t=$(date +%s); mapfile -t G < <(freeg)
  until [ ${#G[@]} -ge $1 ]; do [ $(( $(date +%s) - t )) -gt 7200 ] && { echo "$1 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done; }
waitg 1
mkdir -p $B/cmds_pdstc; cp $C/*.cmd $B/cmds_pdstc/
bash $Q ${G[0]} $B 3600 $C/td1_coco_V6c1fK64apG0PSPDTSTC_smoke5_s42.cmd > $V/gate_vpdstc_g2.log 2>&1 || { echo "smoke cell failed"; exit 1; }
L=$B/td1_coco_V6c1fK64apG0PSPDTSTC_smoke5_s42.log
grep -q "skipped due to error" $L && { echo "smoke: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $L || { echo "smoke: no epoch-4 checkpoint line"; exit 1; }
env -u PYTHONPATH $PY - "$B" <<'PYEOF' || exit 1
import csv, math, sys
B = sys.argv[1]
runs = {tuple(l.split()[:3]): l.split()[3] for l in open(B + "/eval_runs.txt") if len(l.split()) == 4}
def rows(d): return {int(r["epoch"]): r for r in csv.DictReader(open(d + "/log.csv"))}
def args(d):
    a = {}
    for l in open(d + "/args.txt").read().splitlines():
        k = l.split("-", 1)[0]
        a[k] = l[len(k):].strip("-") if k else None
    return a
want = {"hash_target_mode": "siglip_cos", "use_gumbel_softmax": "False", "num_semantic_parts": "5", "num_codebooks": "5", "free_router": "anchors",
        "routing_plan_detach_pool": "True", "plan_distill_select": "kl_lowest", "plan_distill_keep": "0.5", "cibhash_dynamic_tau_space": "centered",
        "cibhash_slot_negatives": "none", "lambda_wasserstein": "0.05", "dataset": "MSCOCO"}
d = runs[("coco", "V6c1fK64apG0PSPDTSTC_smoke5", "42")]; a = args(d); r = rows(d)
pds = rows(runs[("coco", "V6c1fK64apG0PSPDTS_smoke5", "42")])
bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
nonfin = [(e, k) for e, x in r.items() for k, v in x.items() if k.startswith("train_") and v not in ("", None) and not math.isfinite(float(v))]
kf = [r[e].get("train_plan_distill_kept_frac") for e in sorted(r)]
kf_ok = all(x not in ("", None) and 0.0 < float(x) < 1.0 for x in kf)
c0, p0 = float(r[0]["train_loss"]), float(pds[0]["train_loss"]); acted = abs(c0 - p0) > 1e-5
ev = r.get(4, {}).get("eval_mAP_at_R", "")
good = not bad and not nonfin and kf_ok and acted and ev not in ("", None) and max(r) >= 4
print(f"G2 PDSTC smoke: args mismatches {bad}; epochs {sorted(r)}; non-finite {nonfin[:3]}; kept_frac ok {kf_ok}; epoch-0 train_loss {c0:.5f} vs PDS smoke "
      f"{p0:.5f} (different required: {acted}); eval e004 mAP@R {ev} -> {good}")
sys.exit(0 if good else 1)
PYEOF
echo "smoke passed $(date '+%F %T')"
GW=$B/deleted_gate_smoke_weights_20261029_pdstc.txt; echo "# $(date '+%F %T') PDSTC smoke weights after the checks passed: path sha256[:16] bytes" >> $GW
for f in /home/yschoi/GroundedDNA/result/*_td1_coco_V6c1fK64apG0PSPDTSTC_smoke5_s42+bs*/model_state_dict.pth /home/yschoi/GroundedDNA/result/*_td1_coco_V6c1fK64apG0PSPDTSTC_smoke5_s42+bs*/model_state_dict_best.pth; do
  [ -f "$f" ] || continue; echo "$f $(sha256sum "$f" | cut -c1-16) $(stat -c %s "$f")" >> $GW; rm -f "$f"; done
waitg 2
n=${#G[@]}; [ $n -gt 3 ] && n=3
for i in 0 1 2; do s=$((42 + i)); f=$C/td1_coco_V6c1fK64apG0PSPDTSTC_N44_s$s.cmd; [ -s $f ] || { echo "missing $f"; exit 1; }
  $T vpdstc_q$i env PRUNE_LOG=$PL bash $LQ ${G[$((i % n))]} 10800 $f | head -1; done
echo 3 > $V/n_queues_vpdstc.txt; echo "launched 3 PDSTC cells $(date '+%F %T')"
