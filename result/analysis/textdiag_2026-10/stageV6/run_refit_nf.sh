#!/usr/bin/env bash
# Addendum RF-NF (2026-10-29): scratch full-train refit of the v6 base (N9) on NUS-WIDE and Flickr25K, seeds 42-44, no official-test evaluation
# (no --eval; P0 stage-2 isolation). Pin amend19 re-checked (no source change) -> two 1-epoch refit smokes (nus, flickr; s42) -> checks (args,
# isolation line, no final-extraction line, finite losses, final weights) -> smoke weights deleted (recorded) -> 6 cells, two per GPU on GPUs with
# no compute process (never next to the sparse-OT solver) -> refit_nf_done check. Every wait bounded; exits with the failing status.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds_refit_nf; Q=$PWD/$TD/stageL/run_queue_main.sh; LQ=$PWD/$V/run_lr_queue.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PL=$B/pruned_best_checkpoints_20261029_refit_nf.txt
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend19.txt || { echo "source changed since the amendment-19 pin"; exit 1; }
echo "pin amend19 holds: $(wc -l < $V/SOURCE_DIGESTS_amend19.txt) files"
fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((22 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB < 22 GB"; exit 1; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
t0=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 2 ]; do [ $(( $(date +%s) - t0 )) -gt 7200 ] && { echo "2 free GPUs not available for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
mkdir -p $B/cmds_refit_nf; cp $C/*.cmd $B/cmds_refit_nf/
bash $Q ${G[0]} $B 1800 $C/td1_nus_V6fK64apG0PSRF_smoke1_s42.cmd > $V/gate_refit_nus.log 2>&1 & p1=$!
bash $Q ${G[1]} $B 1800 $C/td1_flickr_V6fK64apG0PSRF_smoke1_s42.cmd > $V/gate_refit_flickr.log 2>&1 & p2=$!
gf=0; for p in $p1 $p2; do wait $p || gf=1; done; [ $gf -eq 0 ] || { echo "a refit smoke cell failed"; exit 1; }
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
ok = True
for ds, tag in (("nus", "td1_nus_V6fK64apG0PSRF_smoke1_s42"), ("flickr25k", "td1_flickr_V6fK64apG0PSRF_smoke1_s42")):
    d = runs[(ds, "V6fK64apG0PSRF_smoke1", "42")]; a = args(d); log = open(f"{B}/{tag}.log").read()
    want = {"val_split_ratio": "0.0", "selection_mode": "refit", "final_epoch_eval": "True", "evaluation": "False", "hash_target_mode": "siglip_cos",
            "use_gumbel_softmax": "False", "num_semantic_parts": "5", "num_codebooks": "5", "stop_after_epoch": "1"}
    bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
    rows = list(csv.DictReader(open(d + "/log.csv")))
    nonfin = [(r["epoch"], k) for r in rows for k, v in r.items() if k.startswith("train_") and v not in ("", None) and not math.isfinite(float(v))]
    iso = "[p0-stage2] OFFICIAL TEST ISOLATED" in log; fe = "[final-eval]" in log or "[extraction]" in log
    w = os.path.exists(d + "/model_state_dict.pth")
    good = not bad and not nonfin and iso and not fe and w and len(rows) == 2
    print(f"refit smoke {ds}: args mismatches {bad}; epochs {[r['epoch'] for r in rows]}; non-finite {nonfin[:3]}; isolation line {iso}; "
          f"final-extraction line {fe}; final weights {w} -> {good}")
    ok = ok and good
sys.exit(0 if ok else 1)
PYEOF
echo "refit smokes passed $(date '+%F %T')"
GW=$B/deleted_gate_smoke_weights_20261029_refit_nf.txt; echo "# $(date '+%F %T') refit smoke weights (addendum RF-NF) after the checks passed: path sha256[:16] bytes" >> $GW
for t in td1_nus_V6fK64apG0PSRF_smoke1_s42 td1_flickr_V6fK64apG0PSRF_smoke1_s42; do
  for f in /home/yschoi/GroundedDNA/result/*_${t}+bs*/model_state_dict.pth /home/yschoi/GroundedDNA/result/*_${t}+bs*/model_state_dict_best.pth; do
    [ -f "$f" ] || continue; echo "$f $(sha256sum "$f" | cut -c1-16) $(stat -c %s "$f")" >> $GW; rm -f "$f"; done
done
t0=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 3 ]; do [ $(( $(date +%s) - t0 )) -gt 7200 ] && { echo "3 free GPUs not available for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
i=0
for ds in nus flickr; do for s in 42 43 44; do f=$C/td1_${ds}_V6fK64apG0PSRF_N9_s$s.cmd; [ -s $f ] || { echo "missing $f"; exit 1; }
  g=${G[$((i % 3))]}; $T rfnf_q$i env PRUNE_LOG=$PL bash $LQ $g 3600 $f | head -1; i=$((i + 1)); done; done
echo 6 > $V/n_queues_rfnf.txt
echo "launched 6 refit cells (two per GPU on ${G[*]:0:3}) $(date '+%F %T')"
