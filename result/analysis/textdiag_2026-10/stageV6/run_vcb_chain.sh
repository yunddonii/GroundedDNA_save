#!/usr/bin/env bash
# Addendum CB chain (2026-10-30; copy of run_vpdstc_chain.sh for four arms): pin amend19 (no source change) -> disk guard -> four real 5-epoch
# smokes in parallel (one per free GPU) -> checks per arm (args contain the delta + invariants, finite, e004 eval, epoch-4 checkpoint, no skipped
# mid-eval, epoch-0 train_loss differs from the comparator run's = the delta acted) -> smoke weights deleted (recorded) -> 12 cells in tmux
# vcb_q*, at most two per GPU. Every wait bounded; exits non-zero on failure.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds_cb; Q=$PWD/$TD/stageL/run_queue_main.sh; LQ=$PWD/$V/run_lr_queue.sh
T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh; B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; PL=$B/pruned_best_checkpoints_20261030_cb.txt
ARMS=(V6c1fK64apG0PSLA2 V6c1fK64apG0PSLA2NP V6c1fK64apG0PSAe15LA02 V6c1fK64apG0PSKN)
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend19.txt || { echo "source changed since the amendment-19 pin"; exit 1; }
echo "pin amend19 holds: $(wc -l < $V/SOURCE_DIGESTS_amend19.txt) files"
fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((22 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB < 22 GB"; exit 1; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
waitg() { local t; t=$(date +%s); mapfile -t G < <(freeg)
  until [ ${#G[@]} -ge $1 ]; do [ $(( $(date +%s) - t )) -gt 7200 ] && { echo "$1 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done; }
waitg 4
mkdir -p $B/cmds_cb; cp $C/*.cmd $B/cmds_cb/
pids=(); i=0
for a in "${ARMS[@]}"; do bash $Q ${G[$i]} $B 3600 $C/td1_coco_${a}_smoke5_s42.cmd > $V/gate_vcb_$a.log 2>&1 & pids+=($!); i=$((i + 1)); done
src=0; for p in "${pids[@]}"; do wait "$p" || src=1; done
[ $src -eq 0 ] || { echo "a smoke cell failed (see $V/gate_vcb_*.log)"; exit 1; }
for a in "${ARMS[@]}"; do L=$B/td1_coco_${a}_smoke5_s42.log
  grep -q "skipped due to error" $L && { echo "smoke $a: a mid-eval was skipped due to an error"; exit 1; }
  grep -q "\[epoch-ckpt\] epoch 4" $L || { echo "smoke $a: no epoch-4 checkpoint line"; exit 1; }; done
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
common = {"hash_target_mode": "siglip_cos", "use_gumbel_softmax": "False", "num_semantic_parts": "5", "num_codebooks": "5",
          "free_router": "anchors", "dataset": "MSCOCO", "disable_global_gate": "True", "stop_after_epoch": "5"}
arms = {"V6c1fK64apG0PSLA2": ({"sinkhorn_lambda_a": "0.2", "routing_adaptive_topp": "True", "text_code_kl_path": "text"}, "V6c1fK64apG0PS_N44"),
        "V6c1fK64apG0PSLA2NP": ({"sinkhorn_lambda_a": "0.2", "routing_adaptive_topp": "False", "text_code_kl_path": "text", "plan_distill_target": "premask"}, "V6c1fK64apG0PS_N44"),
        "V6c1fK64apG0PSAe15LA02": ({"sinkhorn_lambda_a": "0.02", "routing_space": "clip_dense", "routing_adaptive_topp": "True"}, "V6c1fK64apG0PSAe15_N44"),
        "V6c1fK64apG0PSKN": ({"sinkhorn_lambda_a": "1.0", "text_code_kl_path": "notext", "routing_adaptive_topp": "True"}, "V6c1fK64apG0PS_N44")}
ok = True
for arm, (want, comp) in arms.items():
    d = runs[("coco", arm + "_smoke5", "42")]; a = args(d); r = rows(d); c = rows(runs[("coco", comp, "42")])
    bad = {k: (a.get(k), v) for k, v in {**common, **want}.items() if a.get(k) != v}
    nonfin = [(e, k) for e, x in r.items() for k, v in x.items() if k.startswith("train_") and v not in ("", None) and not math.isfinite(float(v))]
    l0, c0 = float(r[0]["train_loss"]), float(c[0]["train_loss"]); acted = abs(l0 - c0) > 1e-5
    ev = r.get(4, {}).get("eval_mAP_at_R", "")
    good = not bad and not nonfin and acted and ev not in ("", None) and max(r) >= 4
    ok = ok and good
    print(f"smoke {arm}: args mismatches {bad}; epochs {sorted(r)}; non-finite {nonfin[:3]}; epoch-0 train_loss {l0:.5f} vs {comp} {c0:.5f} "
          f"(different required: {acted}); eval e004 mAP@R {ev} -> {good}")
sys.exit(0 if ok else 1)
PYEOF
echo "smokes passed $(date '+%F %T')"
GW=$B/deleted_gate_smoke_weights_20261030_cb.txt; echo "# $(date '+%F %T') CB smoke weights after the checks passed: path sha256[:16] bytes" >> $GW
for a in "${ARMS[@]}"; do for f in /home/yschoi/GroundedDNA/result/*_td1_coco_${a}_smoke5_s42+bs*/model_state_dict.pth /home/yschoi/GroundedDNA/result/*_td1_coco_${a}_smoke5_s42+bs*/model_state_dict_best.pth; do
  [ -f "$f" ] || continue; echo "$f $(sha256sum "$f" | cut -c1-16) $(stat -c %s "$f")" >> $GW; rm -f "$f"; done; done
fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((22 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB < 22 GB"; exit 1; }
waitg 1
n=${#G[@]}; nq=$((2 * n)); [ $nq -gt 12 ] && nq=12
CM=(); for a in "${ARMS[@]}"; do for s in 42 43 44; do f=$C/td1_coco_${a}_N44_s$s.cmd; [ -s $f ] || { echo "missing $f"; exit 1; }; CM+=("$f"); done; done
for k in $(seq 0 $((nq - 1))); do QC=(); for j in $(seq $k $nq 11); do QC+=("${CM[$j]}"); done
  $T vcb_q$k env PRUNE_LOG=$PL bash $LQ ${G[$((k % n))]} 10800 "${QC[@]}" | head -1; done
echo $nq > $V/n_queues_vcb.txt; echo "launched 12 CB cells in $nq queues on GPUs ${G[*]} $(date '+%F %T')"
