#!/usr/bin/env bash
# Addendum RF-C (2026-10-29): scratch full-train refit of PDS (V6c1fK64apG0PSPDTS, N44) on MS-COCO, seeds 42-44, no official-test evaluation
# (no --eval; P0 stage-2 isolation). Copy of run_refit_nf.sh for one dataset: pin amend19 re-checked -> one 1-epoch refit smoke (s42) -> checks
# (args incl. the PDS flags, isolation line, no final-extraction line, finite losses, final weights) -> smoke weights deleted (recorded) -> 3 cells,
# at most two per GPU on GPUs with no compute process (never next to the sparse-OT solver) -> finals checked -> encode step (codes only, no metric).
# Every wait bounded; exits with the failing status.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds_refit_coco; Q=$PWD/$TD/stageL/run_queue_main.sh; LQ=$PWD/$V/run_lr_queue.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PL=$B/pruned_best_checkpoints_20261029_refit_coco.txt
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend19.txt || { echo "source changed since the amendment-19 pin"; exit 1; }
echo "pin amend19 holds: $(wc -l < $V/SOURCE_DIGESTS_amend19.txt) files"
fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((22 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB < 22 GB"; exit 1; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
t0=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 1 ]; do [ $(( $(date +%s) - t0 )) -gt 7200 ] && { echo "no free GPU for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
mkdir -p $B/cmds_refit_coco; cp $C/*.cmd $B/cmds_refit_coco/
bash $Q ${G[0]} $B 1800 $C/td1_coco_V6c1fK64apG0PSPDTSRF_smoke1_s42.cmd > $V/gate_refit_coco.log 2>&1 || { echo "the refit smoke cell failed"; exit 1; }
env -u PYTHONPATH $PY - "$B" <<'PYEOF' || exit 1
import csv, math, os, sys
B = sys.argv[1]
runs = {tuple(l.split()[:3]): l.split()[3] for l in open(B + "/eval_runs.txt") if len(l.split()) == 4}
def args(d):
    a = {}
    for l in open(d + "/args.txt").read().splitlines():
        k = l.split("-", 1)[0]
        a[k] = l[len(k):].strip("-") if k else None
    return a
tag = "td1_coco_V6c1fK64apG0PSPDTSRF_smoke1_s42"
d = runs[("coco", "V6c1fK64apG0PSPDTSRF_smoke1", "42")]; a = args(d); log = open(f"{B}/{tag}.log").read()
want = {"val_split_ratio": "0.0", "selection_mode": "refit", "final_epoch_eval": "True", "evaluation": "False", "hash_target_mode": "siglip_cos",
        "use_gumbel_softmax": "False", "num_semantic_parts": "5", "num_codebooks": "5", "stop_after_epoch": "1", "dataset": "MSCOCO",
        "routing_plan_detach_pool": "True", "plan_distill_select": "kl_lowest", "plan_distill_keep": "0.5"}
bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
rows = list(csv.DictReader(open(d + "/log.csv")))
nonfin = [(r["epoch"], k) for r in rows for k, v in r.items() if k.startswith("train_") and v not in ("", None) and not math.isfinite(float(v))]
iso = "[p0-stage2] OFFICIAL TEST ISOLATED" in log; fe = "[final-eval]" in log or "[extraction]" in log
w = os.path.exists(d + "/model_state_dict.pth")
good = not bad and not nonfin and iso and not fe and w and len(rows) == 2
print(f"refit smoke coco: args mismatches {bad}; epochs {[r['epoch'] for r in rows]}; non-finite {nonfin[:3]}; isolation line {iso}; "
      f"final-extraction line {fe}; final weights {w} -> {good}")
sys.exit(0 if good else 1)
PYEOF
echo "refit smoke passed $(date '+%F %T')"
GW=$B/deleted_gate_smoke_weights_20261029_refit_coco.txt; echo "# $(date '+%F %T') refit smoke weights (addendum RF-C) after the checks passed: path sha256[:16] bytes" >> $GW
for f in /home/yschoi/GroundedDNA/result/*_td1_coco_V6c1fK64apG0PSPDTSRF_smoke1_s42+bs*/model_state_dict.pth \
         /home/yschoi/GroundedDNA/result/*_td1_coco_V6c1fK64apG0PSPDTSRF_smoke1_s42+bs*/model_state_dict_best.pth; do
  [ -f "$f" ] || continue; echo "$f $(sha256sum "$f" | cut -c1-16) $(stat -c %s "$f")" >> $GW; rm -f "$f"; done
t0=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 2 ]; do [ $(( $(date +%s) - t0 )) -gt 7200 ] && { echo "2 free GPUs not available for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
n=${#G[@]}; [ $n -gt 3 ] && n=3
i=0; for s in 42 43 44; do f=$C/td1_coco_V6c1fK64apG0PSPDTSRF_N44_s$s.cmd; [ -s $f ] || { echo "missing $f"; exit 1; }
  g=${G[$((i % n))]}; $T rfc_q$i env PRUNE_LOG=$PL bash $LQ $g 10800 $f | head -1; i=$((i + 1)); done
alldone() { local i; for i in 0 1 2; do grep -q '^rc=' $RUNS/rfc_q$i.status 2>/dev/null || return 1; done; }
t0=$(date +%s)
until alldone; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "refit cells not finished in 4 h"; exit 1; }; sleep 60; done
rcs=$(for i in 0 1 2; do grep '^rc=' $RUNS/rfc_q$i.status; done | tr '\n' ' '); echo "refit cells: $rcs"
nok=0; for i in 0 1 2; do grep -q '^rc=0$' $RUNS/rfc_q$i.status && nok=$((nok + 1)); done
[ $nok -eq 3 ] || { echo "a refit cell failed ($nok of 3 rc 0)"; exit 1; }
E=(); for s in 42 43 44; do d=$(ls -d /home/yschoi/GroundedDNA/result/*_td1_coco_V6c1fK64apG0PSPDTSRF_N44_s$s+bs*/epoch_ckpt/e044 2>/dev/null | head -1)
  [ -n "$d" ] && [ -f "$d/model_state_dict.pth" ] && [ -f "$d/args.txt" ] || { echo "final e044 missing for s$s"; exit 1; }
  grep -q "OFFICIAL TEST ISOLATED" $B/td1_coco_V6c1fK64apG0PSPDTSRF_N44_s$s.log || { echo "isolation line missing s$s"; exit 1; }
  E+=("$d"); done
echo "finals: ${#E[@]} of 3 $(date '+%F %T')"
t0=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 1 ]; do [ $(( $(date +%s) - t0 )) -gt 7200 ] && { echo "no free GPU for the encode step"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
O=$PWD/$TD/stageT/codes_refit_coco; mkdir -p $O
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=${G[0]} OMP_NUM_THREADS=4 GDNA_NUM_SEMANTIC_PARTS=5 timeout 14400 $PY $PWD/$TD/stageT/dense_test_codes.py \
  --mode encode --workers 16 --runs "${E[@]}" --out_dir $O; rc=$?
echo "encode rc=$rc $(date '+%F %T') (codes only, no metric)"
exit "$rc"
