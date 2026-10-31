#!/usr/bin/env bash
# Addendum TEST-OFF (2026-10-30): matched text-OFF refit on COCO / NUS / Flickr (s42-44) -> official codes (plain encode) -> NUS and Flickr
# scored once; COCO encoded only. Pin amend19 (no source change) -> three 1-epoch refit smokes in parallel -> checks -> smoke weights deleted
# (recorded) -> 9 cells (tmux rfoff_q0..8; GPUs shared with the CB cells, at most three trainer processes per GPU) -> finals check ->
# three encodes in parallel -> scoring (NUS, Flickr). Every wait bounded; exits with the failing status.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds_refit_off; Q=$PWD/$TD/stageL/run_queue_main.sh; LQ=$PWD/$V/run_lr_queue.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PL=$B/pruned_best_checkpoints_20261030_refit_off.txt; MR=/home/yschoi/GroundedDNA/result
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend19.txt || { echo "source changed since the amendment-19 pin"; exit 1; }
echo "pin amend19 holds: $(wc -l < $V/SOURCE_DIGESTS_amend19.txt) files"
fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((22 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB < 22 GB"; exit 1; }
lowg() { local g u k; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u"); echo "$k $g"; done | sort -n -k1,1 -k2,2 | awk -v m=$1 '$1 <= m {print $2}'; }
waitl() { local t; t=$(date +%s); mapfile -t G < <(lowg $2)
  until [ ${#G[@]} -ge $1 ]; do [ $(( $(date +%s) - t )) -gt 7200 ] && { echo "$1 GPUs with <= $2 processes not available for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(lowg $2); done; }
waitl 3 2
mkdir -p $B/cmds_refit_off; cp $C/*.cmd $B/cmds_refit_off/
SM=(td1_coco_S2cK64G0OFFRF_smoke1_s42 td1_nus_S2cK64G0OFFRF_smoke1_s42 td1_flickr_S2condK64G0OFFRF_smoke1_s42)
pids=(); for i in 0 1 2; do bash $Q ${G[$i]} $B 1800 $C/${SM[$i]}.cmd > $V/gate_refit_off_$i.log 2>&1 & pids+=($!); done
gf=0; for p in "${pids[@]}"; do wait "$p" || gf=1; done; [ $gf -eq 0 ] || { echo "a refit smoke cell failed"; exit 1; }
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
for ds, arm, tag in (("coco", "S2cK64G0OFFRF_smoke1", "td1_coco_S2cK64G0OFFRF_smoke1_s42"), ("nus", "S2cK64G0OFFRF_smoke1", "td1_nus_S2cK64G0OFFRF_smoke1_s42"),
                     ("flickr25k", "S2condK64G0OFFRF_smoke1", "td1_flickr_S2condK64G0OFFRF_smoke1_s42")):
    d = runs[(ds, arm, "42")]; a = args(d); log = open(f"{B}/{tag}.log").read()
    want = {"val_split_ratio": "0.0", "selection_mode": "refit", "final_epoch_eval": "True", "evaluation": "False", "hash_target_mode": "siglip_cos",
            "use_gumbel_softmax": "False", "num_semantic_parts": "5", "num_codebooks": "5", "stop_after_epoch": "1", "disable_text_supervision": "True"}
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
GW=$B/deleted_gate_smoke_weights_20261030_refit_off.txt; echo "# $(date '+%F %T') OFF refit smoke weights (addendum TEST-OFF) after the checks passed: path sha256[:16] bytes" >> $GW
for t in "${SM[@]}"; do for f in $MR/*_${t}+bs*/model_state_dict.pth $MR/*_${t}+bs*/model_state_dict_best.pth; do
  [ -f "$f" ] || continue; echo "$f $(sha256sum "$f" | cut -c1-16) $(stat -c %s "$f")" >> $GW; rm -f "$f"; done; done
fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((22 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB < 22 GB"; exit 1; }
waitl 3 2
i=0; for spec in "coco S2cK64G0OFFRF 44" "nus S2cK64G0OFFRF 9" "flickr S2condK64G0OFFRF 9"; do set -- $spec
  for s in 42 43 44; do f=$C/td1_$1_$2_N$3_s$s.cmd; [ -s $f ] || { echo "missing $f"; exit 1; }
    $T rfoff_q$i env PRUNE_LOG=$PL bash $LQ ${G[$((i % ${#G[@]}))]} 10800 $f | head -1; i=$((i + 1)); done; done
echo "launched 9 OFF refit cells on GPUs ${G[*]} $(date '+%F %T')"
alldone() { local k; for k in 0 1 2 3 4 5 6 7 8; do grep -q '^rc=' $RUNS/rfoff_q$k.status 2>/dev/null || return 1; done; }
t0=$(date +%s); until alldone; do [ $(( $(date +%s) - t0 )) -gt 18000 ] && { echo "OFF refit cells not finished in 5 h"; exit 1; }; sleep 60; done
nok=0; for k in 0 1 2 3 4 5 6 7 8; do grep -q '^rc=0$' $RUNS/rfoff_q$k.status && nok=$((nok + 1)); done; echo "OFF refit cells rc 0: $nok of 9"
[ $nok -eq 9 ] || exit 1
declare -A E
for spec in "coco mscoco_setting1_td1_coco_S2cK64G0OFFRF 44" "nus nuswide_setting1_td1_nus_S2cK64G0OFFRF 9" "flickr flickr25k_setting1_td1_flickr_S2condK64G0OFFRF 9"; do set -- $spec
  L=""; for s in 42 43 44; do d=$(ls -d $MR/*+$2_N$3_s$s+bs+64+e+60+proj_lr+0.001 2>/dev/null)/epoch_ckpt/$(printf e%03d $3)
    [ -f "$d/model_state_dict.pth" ] && [ -f "$d/args.txt" ] || { echo "final missing: $1 s$s ($d)"; exit 1; }; L="$L $d"; done; E[$1]="$L"; done
echo "finals: 9 of 9 $(date '+%F %T')"
waitl 3 3
O=$PWD/$TD/stageT; pids=(); i=0
for ds in coco nus flickr; do mkdir -p $O/codes_refit_off/$ds
  env -u PYTHONPATH CUDA_VISIBLE_DEVICES=${G[$i]} OMP_NUM_THREADS=4 GDNA_NUM_SEMANTIC_PARTS=5 timeout 28800 $PY $O/dense_test_codes.py --mode encode --workers 16 \
    --runs ${E[$ds]} --out_dir $O/codes_refit_off/$ds > $O/codes_refit_off/encode_$ds.log 2>&1 & pids+=($!); i=$((i + 1)); done
ef=0; for p in "${pids[@]}"; do wait "$p" || ef=1; done; [ $ef -eq 0 ] || { echo "an encode failed (see $O/codes_refit_off/encode_*.log)"; exit 1; }
ne=$(ls $O/codes_refit_off/*/*/extract_db.npz 2>/dev/null | wc -l); echo "encoded runs with a DB file: $ne of 9 $(date '+%F %T')"; [ "$ne" -eq 9 ] || exit 1
rc=0
for ds in nus flickr; do env -u PYTHONPATH $PY $O/score_test_codes.py --codes_dir $O/codes_refit_off/$ds --runs ${E[$ds]} --out $O/out/test_${ds}_refit_off.json \
  --i_have_the_users_go > $O/codes_refit_off/score_$ds.log 2>&1 || { echo "scoring $ds failed"; rc=1; }; done
echo "scored: $(ls $O/out/test_{nus,flickr}_refit_off.json 2>/dev/null | wc -l) of 2 (COCO encoded only, not scored) $(date '+%F %T')"
exit "$rc"
