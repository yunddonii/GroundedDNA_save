#!/usr/bin/env bash
# Terminal evaluation r1 + storage-route amendment r2 (route_r2/AMENDMENT_TERMINAL_STORAGE_20261105.md; storage only: run dirs, codes and the refit bundle on /data; no recipe / source / seed / split change; no deletion). PREPARED, NOT RUN, NOT ACTIVE until review. Original r1 header follows.
# Terminal evaluation r1 (2026-11-02; terminal_evaluation_plan_20261102.txt r1). PREPARED, NOT RUN. Phases (each refuses without its approval):
#   pins    : check TERMINAL_PINS_20261102.txt and SOURCE_DIGESTS_amend21.txt (read-only; no approval needed).
#   refit   : two 1-epoch refit smokes on TRAINING rows (ON / OFF, s42; args, isolation line, no extraction, finite, weights) -> smoke weights
#             deleted (recorded) -> 6 refit cells (ON 3 + OFF 3) one per idle GPU -> bounded wait -> "finals 6 of 6". Needs APPROVAL_FILE with
#             the line "approve refit plan=<plan sha256>". No official image is touched.
#   encode  : official query / DB codes (dense_test_codes.py --mode encode; first --limit 64 path check, then full) for ON and OFF separately.
#             Reads official images -> needs "approve official_access plan=<plan sha256>" (written by the supervision after the USER's decision).
#   score   : score_test_codes_gf.py once on the 6 runs + terminal_compare.py (ids, GF codes, one mAP@R function, U/N, pair, floor, ON - OFF).
#             Same approval line as encode. Read once.
# The runner never writes an approval file. Every wait is bounded; exits with the failing status.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd /home/yschoi/gdna_textdiag || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; V=$TD/stageV6; ST=$TD/stageT; C=$V/cmds_terminal_coco
PLAN=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/terminal_evaluation_plan_20261102.txt
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh; Q=$TD/stageL/run_queue_main.sh; LQ=$V/run_lr_queue.sh
ROUTE=/data/yschoi/gdna_terminal_route; B=$ROUTE/bundle; R=$ROUTE/result; OUT=$ROUTE/codes_terminal_coco; QR=$ST/route_r2/queue_route.sh; AMEND=$ST/route_r2/AMENDMENT_TERMINAL_STORAGE_20261105.md
ON=td1_coco_V6c1fK64apG0PSLT10W15RF; OFF=td1_coco_S2cK64G0OFFW15RF
approve() { local ph=$1 sha asha; sha=$(sha256sum $PLAN | cut -d' ' -f1); asha=$(sha256sum $AMEND | cut -d' ' -f1)
  [ -n "${APPROVAL_FILE:-}" ] && [ -f "$APPROVAL_FILE" ] && grep -qx "approve $ph plan=$sha amendment=$asha" "$APPROVAL_FILE" || { echo "refusing $ph: no 'approve $ph plan=$sha amendment=$asha' line in APPROVAL_FILE"; exit 3; }; }
pins() { sha256sum -c --quiet $V/SOURCE_DIGESTS_amend21.txt || { echo "amend21 pin broken"; exit 1; }
  sha256sum -c --quiet $ST/TERMINAL_PINS_20261102.txt || { echo "terminal pin broken"; exit 1; }
  sha256sum -c --quiet $ST/route_r2/TERMINAL_PINS_r2.txt || { echo "r2 pin broken"; exit 1; }; echo "pins hold: amend21 + terminal + r2"; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
rundir() { local M; mapfile -t M < <(ls -d $R/*_$1+bs+64+e+60+proj_lr+0.001 2>/dev/null)   # final epoch dir; exactly ONE run dir per tag
  [ ${#M[@]} -eq 1 ] || { echo "rundir $1: ${#M[@]} matching run dirs (need exactly 1): ${M[*]}" >&2; return 1; }; echo "${M[0]}/epoch_ckpt/e044"; }
waitst() { local t0=$(date +%s); for n in "$@"; do until grep -q "^rc=" $RUNS/$n.status 2>/dev/null; do
  [ $(( $(date +%s) - t0 )) -gt 10800 ] && { echo "timeout waiting for $n"; return 1; }; sleep 60; done; grep -q "^rc=0" $RUNS/$n.status || { echo "$n failed"; return 1; }; done; }
case ${1:-} in
pins) pins;;
refit)
  approve refit; pins
  mkdir -p $ROUTE $R $B; fk=$(df -k --output=avail $ROUTE | tail -1); [ "$fk" -ge $((22 * 1024 * 1024)) ] || { echo "disk guard: < 22 GiB free on the output filesystem"; exit 1; }
  hk=$(df -k --output=avail /home | tail -1); [ "$hk" -ge $((4100 * 1024)) ] || { echo "disk guard: /home below the 4100 MiB reserve (logs only go there)"; exit 1; }
  mapfile -t G < <(freeg); [ ${#G[@]} -ge 2 ] || { echo "2 idle GPUs needed for the smokes"; exit 1; }
  mkdir -p $B/cmds_terminal_coco; cp $C/*.cmd $B/cmds_terminal_coco/
  bash $QR $ROUTE ${G[0]} $B 1800 $C/${ON}_smoke1_s42.cmd > $ST/gate_terminal_on.log 2>&1 & p1=$!
  bash $QR $ROUTE ${G[1]} $B 1800 $C/${OFF}_smoke1_s42.cmd > $ST/gate_terminal_off.log 2>&1 & p2=$!
  gf=0; for p in $p1 $p2; do wait $p || gf=1; done; [ $gf -eq 0 ] || { echo "a refit smoke failed"; exit 1; }
  env -u PYTHONPATH $PY - "$B" "$ON" "$OFF" <<'PYEOF' || exit 1
import csv, math, os, sys
B, ON, OFF = sys.argv[1:]
runs = {tuple(l.split()[:3]): l.split()[3] for l in open(B + "/eval_runs.txt") if len(l.split()) == 4}
def args(d):
    a = {}
    for l in open(d + "/args.txt").read().splitlines():
        k = l.split("-", 1)[0]; a[k] = l[len(k):].strip("-") if k else None
    return a
ok = True
for tag, off in ((ON, False), (OFF, True)):
    arm = tag.replace("td1_coco_", "") + "_smoke1"; d = runs[("coco", arm, "42")]; a = args(d); log = open(f"{B}/{tag}_smoke1_s42.log").read()
    want = {"val_split_ratio": "0.0", "selection_mode": "refit", "final_epoch_eval": "True", "evaluation": "False", "hash_target_mode": "siglip_cos",
            "use_gumbel_softmax": "False", "num_semantic_parts": "5", "num_codebooks": "5", "stop_after_epoch": "1", "lambda_wasserstein": "0.15",
            "disable_text_supervision": str(off)}
    bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
    rows = list(csv.DictReader(open(d + "/log.csv")))
    nonfin = [(r["epoch"], k) for r in rows for k, v in r.items() if k.startswith("train_") and v not in ("", None) and not math.isfinite(float(v))]
    iso = "[p0-stage2] OFFICIAL TEST ISOLATED" in log; fe = "[final-eval]" in log or "[extraction]" in log; w = os.path.exists(d + "/model_state_dict.pth")
    good = not bad and not nonfin and iso and not fe and w and len(rows) == 2
    print(f"refit smoke {tag}: args mismatches {bad}; non-finite {nonfin[:3]}; isolation {iso}; extraction line {fe}; weights {w} -> {good}"); ok = ok and good
sys.exit(0 if ok else 1)
PYEOF
  echo "smoke weights kept on the route (r2: no deletion)"
  mapfile -t G < <(freeg); [ ${#G[@]} -ge 6 ] || { echo "6 idle GPUs needed (found ${#G[@]})"; exit 1; }
  EXEC=$(date +%Y%m%d%H%M%S); i=0; names=()                                  # this execution's queue names; old statuses never count
  for tag in $ON $OFF; do for s in 42 43 44; do f=$C/${tag}_N44_s$s.cmd; [ -s $f ] || { echo "missing $f"; exit 1; }
    for p in $R/*_${tag}_N44_s$s+bs+64+e+60+proj_lr+0.001; do [ -e "$p" ] && { echo "refusing: a run dir already exists for ${tag}_N44_s$s ($p)"; exit 1; }; done
    nm=rtc_${EXEC}_q$i; [ -e $RUNS/$nm.status ] && { echo "refusing: $RUNS/$nm.status exists"; exit 1; }
    lo=$($T $nm bash $QR $ROUTE ${G[$i]} $B 5400 $f 2>&1); lrc=$?
    echo "$lo" | head -1; [ $lrc -eq 0 ] && echo "$lo" | grep -q "^STARTED tmux session '$nm'" || { echo "launch of $nm failed (rc $lrc)"; exit 1; }
    names+=($nm); i=$((i + 1)); done; done
  waitst "${names[@]}" || exit 1
  n=0; for tag in $ON $OFF; do for s in 42 43 44; do d=$(rundir ${tag}_N44_s$s) || exit 1; [ -s "$d/model_state_dict.pth" ] && [ -s "$d/args.txt" ] && n=$((n + 1)); done; done
  echo "finals: $n of 6"; [ $n -eq 6 ] || exit 1;;
encode)
  approve official_access; pins; mkdir -p $OUT; rc=0
  for tag in $ON $OFF; do ds=(); for s in 42 43 44; do e=$(rundir ${tag}_N44_s$s) || exit 1; ds+=("$e"); done
    mapfile -t G < <(freeg); [ ${#G[@]} -ge 1 ] || { echo "no idle GPU"; exit 1; }
    EV="env -u PYTHONPATH CUDA_VISIBLE_DEVICES=${G[0]} OMP_NUM_THREADS=4 GDNA_NUM_SEMANTIC_PARTS=5"
    $EV timeout 1800 $PY $ST/dense_test_codes.py --mode encode --workers 16 --runs "${ds[@]}" --out_dir $ROUTE/codes_terminal_coco_limit64/$tag --limit 64 > $ST/encode_limit64_$tag.log 2>&1 || { echo "limit-64 path check failed ($tag)"; exit 1; }
    $EV timeout 28800 $PY $ST/dense_test_codes.py --mode encode --workers 16 --runs "${ds[@]}" --out_dir $OUT > $ST/encode_$tag.log 2>&1 || rc=1
  done
  n=$(ls $OUT/*__e044/extract_db.npz 2>/dev/null | wc -l); echo "DB code files: $n of 6"; [ $n -eq 6 ] || rc=1; exit $rc;;
score)
  approve official_access; pins
  runs=(); con=(); coff=()
  for tag in $ON $OFF; do for s in 42 43 44; do e=$(rundir ${tag}_N44_s$s) || exit 1; runs+=("$e")
    cdir=$OUT/$(basename $(dirname $(dirname $e)))__e044; [ -s $cdir/extract_db.npz ] || { echo "codes missing $cdir"; exit 1; }
    [ $tag = $ON ] && con+=("$cdir") || coff+=("$cdir"); done; done
  env -u PYTHONPATH $PY $ST/score_test_codes_gf.py --codes_dir $OUT --runs "${runs[@]}" --out $ST/out/test_terminal_coco_gf.json --i_have_the_users_go > $ST/score_terminal_coco.log 2>&1 || { echo "GF scoring failed"; exit 1; }
  env -u PYTHONPATH $PY $ST/terminal_compare.py --ours_on "${con[@]}" --ours_off "${coff[@]}" --baselines $TD/stageRA/baseline_reproj/jobs.txt \
    --dataset MSCOCO --gf_scores_json $ST/out/test_terminal_coco_gf.json --out $ST/out/terminal_compare_coco.json > $ST/terminal_compare_coco.log 2>&1 || { echo "comparison failed"; exit 1; }
  echo "terminal COCO scored once $(date '+%F %T')";;
*) echo "usage: run_terminal_coco_r2.sh pins|refit|encode|score"; exit 2;;
esac
