#!/usr/bin/env bash
# Addendum LAMD chain (2026-10-31; copy of run_vlam_chain.sh): pin amend20 -> disk guard -> three real 5-epoch smokes (one per dataset) -> checks
# (the four lambdas as intended + invariants, finite, e004 eval, epoch-4 checkpoint, no skipped mid-eval, epoch-0 loss differs from the base) ->
# smoke weights deleted (recorded) -> 36 cells in 12 tmux queues vlamd_q*, GPUs with <= 2 compute processes. Every wait bounded.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds_lamd; Q=$PWD/$TD/stageL/run_queue_main.sh; LQ=$PWD/$V/run_lr_queue.sh
T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh; B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; PL=$B/pruned_best_checkpoints_20261031_lamd.txt; MR=/home/yschoi/GroundedDNA/result
SM=(td1_coco_V6c1fK64apG0PSLCBH td1_nus_V6fK64apG0PSLTHH td1_flickr_V6fK64apG0PSLTMH)
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend20.txt || { echo "source changed since the amendment-20 pin"; exit 1; }
echo "pin amend20 holds: $(wc -l < $V/SOURCE_DIGESTS_amend20.txt) files"
fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((45 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB < 45 GB (36 cells)"; exit 1; }
lowg() { local g u k; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u"); echo "$k $g"; done | sort -n -k1,1 -k2,2 | awk -v m=$1 '$1 <= m {print $2}'; }
waitl() { local t; t=$(date +%s); mapfile -t G < <(lowg $2)
  until [ ${#G[@]} -ge $1 ]; do [ $(( $(date +%s) - t )) -gt 7200 ] && { echo "$1 GPUs with <= $2 processes not available for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(lowg $2); done; }
waitl 3 1
mkdir -p $B/cmds_lamd; cp $C/*.cmd $B/cmds_lamd/
pids=(); i=0
for t in "${SM[@]}"; do bash $Q ${G[$i]} $B 3600 $C/${t}_smoke5_s42.cmd > $V/gate_vlamd_$t.log 2>&1 & pids+=($!); i=$((i + 1)); done
src=0; for p in "${pids[@]}"; do wait "$p" || src=1; done
[ $src -eq 0 ] || { echo "a smoke cell failed (see $V/gate_vlamd_*.log)"; exit 1; }
for t in "${SM[@]}"; do L=$B/${t}_smoke5_s42.log
  grep -q "skipped due to error" $L && { echo "smoke $t: a mid-eval was skipped due to an error"; exit 1; }
  grep -q "\[epoch-ckpt\] epoch 4" $L || { echo "smoke $t: no epoch-4 checkpoint line"; exit 1; }; done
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
          "free_router": "anchors", "disable_global_gate": "True", "stop_after_epoch": "5", "text_code_kl_path": "text"}
cases = [("coco", "V6c1fK64apG0PSLCBH", {"lambda_cibhash_ntxent": "2.25", "lambda_text_hash_ntxent": "0.1", "lambda_xmodal_commit": "0.1", "lambda_text_code_kl": "0.1"}, "V6c1fK64apG0PS_N44"),
         ("nus", "V6fK64apG0PSLTHH", {"lambda_cibhash_ntxent": "1.5", "lambda_text_hash_ntxent": "0.1", "lambda_xmodal_commit": "0.05", "lambda_text_code_kl": "0.05"}, "V6fK64apG0PS_N9"),
         ("flickr25k", "V6fK64apG0PSLTMH", {"lambda_cibhash_ntxent": "1.0", "lambda_text_hash_ntxent": "0.05", "lambda_xmodal_commit": "0.1", "lambda_text_code_kl": "0.1"}, "V6fK64apG0PS_N9")]
ok = True
for ds, arm, lam, comp in cases:
    d = runs[(ds, arm + "_smoke5", "42")]; a = args(d); r = rows(d); c = rows(runs[(ds, comp, "42")])
    want = {**common, **lam}
    bad = {k: (a.get(k), x) for k, x in want.items() if a.get(k) != x}
    nonfin = [(e, k) for e, x in r.items() for k, val in x.items() if k.startswith("train_") and val not in ("", None) and not math.isfinite(float(val))]
    l0, c0 = float(r[0]["train_loss"]), float(c[0]["train_loss"]); acted = abs(l0 - c0) > 1e-5
    ev = r.get(4, {}).get("eval_mAP_at_R", "")
    good = not bad and not nonfin and acted and ev not in ("", None) and max(r) >= 4
    ok = ok and good
    print(f"smoke {ds} {arm}: args mismatches {bad}; epochs {sorted(r)}; non-finite {nonfin[:3]}; epoch-0 train_loss {l0:.5f} vs {comp} {c0:.5f} "
          f"(different: {acted}); eval e004 mAP@R {ev} -> {good}")
sys.exit(0 if ok else 1)
PYEOF
echo "smokes passed $(date '+%F %T')"
GW=$B/deleted_gate_smoke_weights_20261031_lamd.txt; echo "# $(date '+%F %T') LAMD smoke weights after the checks passed: path sha256[:16] bytes" >> $GW
for t in "${SM[@]}"; do for f in $MR/*_${t}_smoke5_s42+bs*/model_state_dict.pth $MR/*_${t}_smoke5_s42+bs*/model_state_dict_best.pth; do
  [ -f "$f" ] || continue; echo "$f $(sha256sum "$f" | cut -c1-16) $(stat -c %s "$f")" >> $GW; rm -f "$f"; done; done
fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((40 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB < 40 GB"; exit 1; }
waitl 4 1
CM=(); for a in V6c1fK64apG0PSLCBH V6c1fK64apG0PSLCBL V6c1fK64apG0PSLTHH V6c1fK64apG0PSLTMH; do for s in 42 43 44; do CM+=("$C/td1_coco_${a}_N44_s$s.cmd"); done; done
for ds in nus flickr; do for a in V6fK64apG0PSLCBH V6fK64apG0PSLCBL V6fK64apG0PSLTHH V6fK64apG0PSLTMH; do for s in 42 43 44; do CM+=("$C/td1_${ds}_${a}_N9_s$s.cmd"); done; done; done
for f in "${CM[@]}"; do [ -s "$f" ] || { echo "missing $f"; exit 1; }; done
n=${#G[@]}
[ ${#CM[@]} -eq 36 ] || { echo "cell count ${#CM[@]} != 36"; exit 1; }
for k in $(seq 0 11); do QC=(); for j in $(seq $k 12 35); do QC+=("${CM[$j]}"); done
  $T vlamd_q$k env PRUNE_LOG=$PL bash $LQ ${G[$((k % n))]} 10800 "${QC[@]}" | head -1; done
echo 12 > $V/n_queues_vlamd.txt; echo "launched 36 LAMD cells in 12 queues on GPUs ${G[*]} $(date '+%F %T')"
