#!/usr/bin/env bash
# TF runner (2026-12-11; PREREGISTRATION_TF.md section 5). Derived from the stage-TW runner (diff kept in run_tf_vs_tw.diff; same cell /
# queue / gpu / df helpers).
#   run_tf.sh smoke "Ga Gb"                  the BU0TFS and BU0TFD Flickr s42 stop-1 smokes, one per GPU in parallel (1200 s each), then
#                                             check_tf.py smoke -> out/smoke/SMOKE_OK.json. (No replay gate: the tree is the TR tree;
#                                             PINS_TF re-pins every stage-TW pinned path.)
#   run_tf.sh cells "G0 G1 G2 G3 G4 G5"      arms BU0TFS (G0-G2 = seeds 42 / 43 / 44) and BU0TFD (G3-G5 = seeds 42 / 43 / 44); each GPU
#                                             runs its (arm, seed) COCO (7200 s) -> NUS (7200 s) -> Flickr (3600 s); kill-after 60; a
#                                             queue stops at its own first failure. AMEND2 (2026-12-11): needs the re-admission gate
#                                             out/smoke_recheck_v2/SMOKE_OK_v2.json (smoke_recheck_v2.sh), identity-checked below; the
#                                             original out/smoke/SMOKE_OK.json was never written (smoke check FAIL, rc 31) and is not read.
#                                             Pre-AMEND2 runner: v1_preserved/run_tf_pre_amend2_c25f0e8e.sh.
#                                             Then (only if 18/18 rc 0) check_tf.py cells -> size caps -> PIN verify -> CELLS_OK.json ->
#                                             table_tf.py once.
# Preflight before any dispatch: output dir absent; PINS_TF.txt verified; gen_tf.py --check; no run dir for any tag (main and worktree
# result/); /home free floor; GPU indices valid / distinct / idle. Runs once, never retries, never overwrites, never deletes.
# rc: 2 usage, 3 pins, 4 output / run dir exists, 5 construction check, 6 disk, 7 GPU busy / query failed, 8 smoke evidence missing,
#     10 a cell failed, 11 run dir count wrong, 12 pins changed, 13 size cap, 14 checker failed, 18 record not written, 19 table failed
set -u
L=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTF
WT=/home/yschoi/gdna_textdiag
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
R=/home/yschoi/GroundedDNA/result; WR=/home/yschoi/gdna_textdiag/result
SUF=+bs+64+e+60+proj_lr+0.001
PINS=$L/PINS_TF.txt
CAP_RUN=2147483648
FC=td1_coco_V6c1fK64apG0PSLT10W15; FN=td1_nus_V6fK64apG0PS; FF=td1_flickr_V6fK64apG0PS
pins() { ( cd / && timeout --kill-after=30 1800 sha256sum --check --strict --quiet $PINS ) || { echo "[tf] pins broken (or the check timed out)"; return 1; }; }
floor() { local dfo dfrc fm; dfo=$(timeout 60 df -k --output=avail /home); dfrc=$?
  [ "$dfrc" -eq 0 ] || { echo "[tf] df failed (rc $dfrc)"; return 1; }
  fm=$(printf '%s\n' "$dfo" | tail -1 | tr -d ' ')
  [[ "$fm" =~ ^[0-9]+$ ]] || { echo "[tf] df value '$fm' not numeric"; return 1; }
  [ $((fm / 1024)) -ge $1 ] || { echo "[tf] /home free $((fm / 1024)) MiB < $1"; return 1; }; echo "[tf] /home free $((fm / 1024)) MiB (floor $1)"; }
gpuvalid() { local VALID g; declare -A SEEN; VALID=$(timeout 60 nvidia-smi --query-gpu=index --format=csv,noheader) || { echo "[tf] GPU index query failed"; return 7; }
  for g in "$@"; do [[ "$g" =~ ^[0-9]+$ ]] && echo "$VALID" | tr -d ' ' | grep -qx "$g" || { echo "[tf] not a GPU index: $g"; return 2; }
    [ -z "${SEEN[$g]:-}" ] || { echo "[tf] GPU $g given twice"; return 2; }; SEEN[$g]=1; done; return 0; }
gpufree() { local g u apps; apps=$(timeout 60 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "[tf] GPU query failed"; return 1; }
  for g in "$@"; do u=$(timeout 60 nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g") && [ -n "$u" ] || { echo "[tf] GPU $g query failed"; return 1; }
    echo "$apps" | grep -q "$u" && { echo "[tf] GPU $g busy"; return 1; }; done; return 0; }
nodir() { local t; for t in "$@"; do [ "$(ls -d $R/*_${t}+bs+* $WR/*_${t}+bs+* 2>/dev/null | wc -l)" -eq 0 ] || { echo "[tf] a run dir for $t exists"; return 1; }; done; }
onedir() { local m; mapfile -t m < <(ls -d $R/*_$1$SUF 2>/dev/null); [ ${#m[@]} -eq 1 ] || { echo "[tf] run dir for $1: ${#m[@]}" >&2; return 1; }; echo "${m[0]}"; }
size_ok() { local p=$1 cap=$2 out rc b; out=$(timeout --kill-after=30 300 du -sb -- "$p"); rc=$?; b=$(printf '%s' "$out" | cut -f1)
  [ $rc -eq 0 ] && [[ "$b" =~ ^[0-9]+$ ]] || { echo "[tf] size of $p not measurable (du rc $rc, '$b')"; return 1; }
  echo "$b	$p" >> $OUT/sizes.tsv; [ "$b" -le "$cap" ] || { echo "[tf] $p over the cap (kept)"; return 1; }; }
# cell <gpu> <uuid> <tag> <timeout s>
cell() { local g=$1 u=$2 t=$3 tmo=$4 CMD rc s0 s1; CMD=$(cat $L/cmds/$t.cmd) || return 1; s0=$(date +%s)
  ( echo "GPU=$g UUID=$u"; echo "CMD=$CMD"; cd $WT; date
    timeout --kill-after=60 "$tmo" env -u PYTHONPATH -u POSTBIO_DUMP CUDA_VISIBLE_DEVICES="$g" GDNA_NUM_SEMANTIC_PARTS=5 $PY ${CMD#python }; rc=$?
    echo "rc=$rc"; date; exit "$rc" ) > $OUT/$t.log 2>&1; rc=$?; s1=$(date +%s)
  echo "$rc|$t" >> $OUT/cells.txt
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$t" "$g" "$u" "$(date -d @$s0 '+%F %T')" "$(date -d @$s1 '+%F %T')" $((s1 - s0)) "$rc" >> $OUT/timings.tsv
  echo "[tf] $t rc=$rc $((s1 - s0)) s $(date '+%F %T')"; return "$rc"; }
queue() { local g=$1 u=$2 x; shift 2; for x in "$@"; do
    cell "$g" "$u" "${x%%:*}" "${x##*:}" || { local y skip=0; for y in "$@"; do [ $skip -eq 1 ] && echo "${y%%:*}" >> $OUT/not_started.txt
        [ "$y" = "$x" ] && skip=1; done; return 1; }; done; return 0; }
uuids() { local i; U=(); for i in "${!G[@]}"; do U[$i]=$(timeout 60 nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${G[$i]}") && [ -n "${U[$i]}" ] || { echo "[tf] GPU ${G[$i]} uuid query failed"; return 1; }
  printf '%s\t%s\n' "${G[$i]}" "${U[$i]}" >> $OUT/gpu_map.tsv; done; }

MODE=${1:-}
case "$MODE" in
  smoke) [ $# -eq 2 ] || { echo "usage: run_tf.sh smoke \"Ga Gb\" | cells \"G0 .. G5\""; exit 2; }; ARG=$2 ;;
  cells) [ $# -eq 2 ] || { echo "usage: run_tf.sh smoke \"Ga Gb\" | cells \"G0 .. G5\""; exit 2; }; ARG=$2 ;;
  *) echo "mode must be smoke or cells"; exit 2 ;;
esac
read -ra G <<< "$ARG"
case "$MODE" in
  smoke) [ ${#G[@]} -eq 2 ] || { echo "give exactly 2 GPUs"; exit 2; }; OUT=$L/out/smoke
         TAGS=(${FF}BU0TFS_smoke1_s42 ${FF}BU0TFD_smoke1_s42); TMO=(1200 1200); FLOOR=21500 ;;
  cells) [ ${#G[@]} -eq 6 ] || { echo "give exactly 6 GPUs"; exit 2; }; OUT=$L/out/cells
         TAGS=(); for arm in BU0TFS BU0TFD; do for s in 42 43 44; do TAGS+=(${FC}${arm}_N59_s$s ${FN}${arm}_N59_s$s ${FF}${arm}_N59_s$s); done; done
         FLOOR=37500 ;;
esac
[ ! -e $OUT ] || { echo "[tf] $OUT exists; runs once"; exit 4; }
PIN_SHA=$(sha256sum $PINS | cut -c1-64) || exit 3
pins || exit 3
if [ "$MODE" = cells ]; then
  timeout 120 $PY -I - "$L" "$PIN_SHA" <<'GATEEOF' || { echo "[tf] no valid SMOKE_OK_v2.json for this PIN file"; exit 8; }
import hashlib, json, os, sys
L, pin = sys.argv[1], sys.argv[2]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
g = json.load(open(os.path.join(L, "out", "smoke_recheck_v2", "SMOKE_OK_v2.json")))
FF = "td1_flickr_V6fK64apG0PS"
assert g["version"] == "tf_smoke_ok_v2" and g["pass"] is True, "version / pass"
assert g["new_pins_sha256"] == pin, "gate PIN != current PINS_TF"
assert g["original_pins_sha256"] == "2ab7e6226f734e1f8010e5134d1cc75d3b7e95de3285bf04d3800de651cd5645", "original PIN"
assert g["original_pins_sha256"] == sha(os.path.join(L, "out", "smoke", "PINS_at_start.txt")), "original PIN copy"
assert g["checker_sha256"] == sha(os.path.join(L, "check_tf.py")), "checker changed since the recheck"
assert g["recheck_check_sha256"] == sha(os.path.join(L, "out", "smoke_recheck_v2", "smoke_check.json")), "recheck JSON"
assert g["original_fail_check_sha256"] == sha(os.path.join(L, "out", "smoke", "smoke_check.json")), "original FAIL JSON"
assert g["original_cells_txt_sha256"] == sha(os.path.join(L, "out", "smoke", "cells.txt")), "original cells.txt"
assert g["tags"] == [FF + "BU0TFS_smoke1_s42", FF + "BU0TFD_smoke1_s42"], "tags"
assert json.load(open(os.path.join(L, "out", "smoke_recheck_v2", "smoke_check.json")))["pass"] is True, "recheck pass"
print("[tf] SMOKE_OK_v2 admitted")
GATEEOF
fi
( cd $L && timeout --kill-after=30 600 $PY -B -I gen_tf.py --check > /dev/null ) || { echo "[tf] construction check failed"; exit 5; }
nodir "${TAGS[@]}" || exit 4
floor $FLOOR || exit 6
gpuvalid "${G[@]}"; v=$?; [ $v -eq 0 ] || exit $v
gpufree "${G[@]}" || exit 7
mkdir -p $OUT || exit 4
cp $PINS $OUT/PINS_at_start.txt || exit 4
declare -a U; uuids || exit 7
: > $OUT/cells.txt; : > $OUT/not_started.txt; printf 'tag\tgpu\tuuid\tstart\tend\tseconds\trc\n' > $OUT/timings.tsv
echo "[tf] $MODE start $(date '+%F %T %Z'); pins $PIN_SHA; runner $(sha256sum $0 | cut -c1-64); GPUs ${G[*]}"
pids=()
if [ "$MODE" = smoke ]; then
  for i in 0 1; do ( queue ${G[$i]} ${U[$i]} "${TAGS[$i]}:${TMO[$i]}" ) & pids+=($!); done
else
  for i in 0 1 2 3 4 5; do ( queue ${G[$i]} ${U[$i]} "${TAGS[$((3 * i))]}:7200" "${TAGS[$((3 * i + 1))]}:7200" "${TAGS[$((3 * i + 2))]}:3600" ) & pids+=($!); done
fi
crc=0; for p in "${pids[@]}"; do wait $p || crc=1; done
n=${#TAGS[@]}; n0=$(grep -c '^0|' $OUT/cells.txt)
[ $crc -eq 0 ] && [ "$n0" -eq $n ] && [ "$(wc -l < $OUT/cells.txt)" -eq $n ] || {
  echo "[tf] at least one cell failed (rc 0: $n0 of $n): $(tr '\n' ' ' < $OUT/cells.txt); not started: $(tr '\n' ' ' < $OUT/not_started.txt); nothing checked"; exit 10; }
declare -a RD; for t in "${TAGS[@]}"; do x=$(onedir $t) || exit 11; RD+=("$x"); done
timeout --kill-after=30 3600 $PY -B -I $L/check_tf.py $MODE --logdir $OUT --out $OUT/${MODE}_check.json > $OUT/${MODE}_check.log 2>&1 \
  || { echo "[tf] check_tf $MODE FAILED: see $OUT/${MODE}_check.json"; exit 14; }
for d in "${RD[@]}"; do size_ok "$d" $CAP_RUN || exit 13; done
[ "$(sha256sum $PINS | cut -c1-64)" = "$PIN_SHA" ] && cmp -s $PINS $OUT/PINS_at_start.txt || { echo "[tf] the PIN file changed during the run"; exit 12; }
pins || exit 12
REC=$OUT/$([ "$MODE" = smoke ] && echo SMOKE_OK.json || echo CELLS_OK.json)
timeout --kill-after=30 300 $PY -I - "$OUT" "$MODE" "$PIN_SHA" "$0" "$REC" "BU0TFS,BU0TFD" > $OUT/record.log 2>&1 <<'PYEOF' || { echo "[tf] record not written"; exit 18; }
import csv, hashlib, json, os, sys
out, mode, pin, runner, rec, arm = sys.argv[1:7]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
chk = json.load(open(os.path.join(out, f"{mode}_check.json")))
tim = list(csv.DictReader(open(os.path.join(out, "timings.tsv")), delimiter="\t"))
r = {"tf": mode, "arms": arm.split(","), "pass": chk.get("pass") is True and all(t["rc"] == "0" for t in tim), "pins_sha256": pin,
     "pins_at_start_copy_sha256": sha(os.path.join(out, "PINS_at_start.txt")), "runner_sha256": sha(runner),
     "check_sha256": sha(os.path.join(out, f"{mode}_check.json")), "timings": tim,
     "gpu_map": open(os.path.join(out, "gpu_map.tsv")).read().splitlines(), "sizes": open(os.path.join(out, "sizes.tsv")).read().splitlines()}
assert r["pass"] and r["pins_at_start_copy_sha256"] == pin
json.dump(r, open(rec, "x"), indent=1)
print(json.dumps({k: r[k] for k in ("tf", "arms", "pass", "pins_sha256")}))
PYEOF
echo "[tf] $MODE ok $(date '+%F %T %Z') -> $REC"
if [ "$MODE" = cells ]; then
  timeout --kill-after=30 1800 $PY -B -I $L/table_tf.py --cells_check $OUT/cells_check.json --out_dir $L/out/table > $OUT/table.log 2>&1 \
    || { echo "[tf] table_tf failed (see $OUT/table.log)"; exit 19; }
  echo "[tf] table written $(date '+%F %T %Z'): $L/out/table/TABLE_TF.md"
fi
exit 0
