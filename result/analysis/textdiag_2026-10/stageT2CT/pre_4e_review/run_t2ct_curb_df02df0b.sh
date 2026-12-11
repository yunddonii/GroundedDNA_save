#!/usr/bin/env bash
# T2CT CUR-B 9 + G-nest v2 runner (2026-11-29; PREREGISTRATION_T2CT 74d5679a §3 + AMEND1 05b334da F2 + AMEND2 981f9ba3 G2;
# manifests/GNEST_REF_MANIFEST_v2.json bcaa8001). NOT run: submitted for review.
# Usage (from the reviewed local wrapper v2): run_t2ct_curb.sh "G0 G1 G2 G3 G4 G5"    six distinct real, idle GPU indices
#   preflight (ALL before the first dispatch; any miss = no cell starts):
#     out/curb absent; PINS_T2CT_CURB.txt verified and copied (start copy); gen_t2ct.py --check;
#     gate-1 completion evidence (GATE1_OK.json bytes = 77bfb059.., pass true, start PIN 6bf31c6d..; gate-1 tmux status bytes = 4f33cbd8..,
#     rc=0); applied-source identity (POST_APPLY_SHA256.txt bytes = ad63f3eb.., its 4 lines verify on the shared tree);
#     G-nest preflight (check_t2ct_gnest.py preflight: manifest bytes = bcaa8001.., version 2, complete, exactly the 9 entries, every
#     reference file and new-key source file present with the manifest sha); no command path resolves into /data; the 9 CUR-B run dirs
#     absent (main result/ and the worktree result/); /home free >= 20000 + 9 x 2048 MiB; GPU indices valid / distinct / idle
#   cells : six queues in parallel, one per GPU: Q0-Q2 = COCO s42 / s43 / s44 on G0-G2; Q3-Q5 = NUS s -> Flickr s (s 42 / 43 / 44) on
#           G3-G5. Per-cell timeout COCO 7200 s, NUS 7200 s, Flickr 3600 s (kill-after 60; about 2 x the TCX BASE N59 times measured on
#           11-28 under the same six-cell load: COCO 3306-3548 s, NUS 3568-3614 s, Flickr 1730-1786 s). A queue stops at its own first
#           failure (the later cell of that queue is not started and is listed as not started); queues already running are not killed.
#           Every cell's rc, GPU index + UUID, start, end and seconds go to out/curb/timings.tsv.
#   gates : only if all 9 cells end rc 0: exactly one run dir per tag -> check_t2ct_gnest.py gate (all 9 entries, per-entry PASS /
#           NOT ESTABLISHED, every failed item kept) -> size caps (each run <= 2 GiB, out/curb <= 1 GiB) -> PIN identity + verify ->
#           out/curb/CURB_OK.json. Any failed cell = rc 10 and NO gate is read (the logs, timings and run dirs stay as they are).
# Time limits (every stage bounded; worst case about 6.9 h, typical estimate about 1.6 h): PIN check 1800 s each, construction check 600 s,
# evidence / applied-source checks 120 s each, G-nest preflight 1800 s, path check 120 s, df 60 s, cells 10920 s worst (NUS + Flickr
# queue incl. kill-after), G-nest gate 3600 s, ten du 300 s each, record 300 s. Launch under an outer limit as well:
#   GDNA_TMUX_STATE_DIR=<state dir> tmux_local_run.sh <name> timeout --kill-after=120 28800 bash run_t2ct_curb.sh "G0 .. G5"
# Never falls back to /data (it calls no /data path; the launcher is the local wrapper). Runs once (out/curb must be absent); stops at the
# first failure; never retries, never overwrites, never deletes.
# rc: 2 usage, 3 pins, 4 output / run dir exists, 5 construction / path check, 6 disk, 7 GPU busy / query failed,
#     8 gate-1 evidence or applied-source identity failed, 9 G-nest preflight failed (a reference missing or changed),
#     10 a cell failed, 11 run dir count wrong, 12 pins changed during the run, 13 size cap exceeded / not measurable,
#     15 G-nest gate failed (at least one entry NOT ESTABLISHED), 18 record not written
set -u
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT
WT=/home/yschoi/gdna_textdiag
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python
TRAIN_PY=$PYB/python
R=/home/yschoi/GroundedDNA/result; WR=/home/yschoi/gdna_textdiag/result
SUF=+bs+64+e+60+proj_lr+0.001
PINS=$T/PINS_T2CT_CURB.txt
OUT=$T/out/curb
MAN=$T/manifests/GNEST_REF_MANIFEST_v2.json; MAN_SHA=bcaa8001278cf67a55844028324625697b50ab55cf55c88275aab6a7f58c8734
G1OK=$T/out/gate1/GATE1_OK.json; G1OK_SHA=77bfb0593188375213025d192fbc24f4e4adffaa945fa74931dabe1042411869
G1PIN=6bf31c6defc8ddd4cccdeafdff016abc998d4a0718fe572e86dad025b129dcc7
G1ST=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux/t2ct_gate1_20261129.status
G1ST_SHA=4f33cbd8ad4b5b92e669c2274a4aa1c66c5ef2ac3675b1c53a8611cff3c1de89
APPLIED=/home/yschoi/gdna_bb_dev/t2ct_20261129/POST_APPLY_SHA256.txt; APPLIED_SHA=ad63f3eb883509aae68ae0a41b92519feb07273ad919b78558d0b1bd2cbfa6e5
APPLIED_TREE=$WT
CAP_RUN=2147483648; CAP_OUT=1073741824
FLOOR_MIB=38432
TMO_COCO=7200; TMO_NUS=7200; TMO_FLICKR=3600
TAGS=(td1_coco_V6c1fK64apG0PSLT10W15CURB_N59_s42 td1_coco_V6c1fK64apG0PSLT10W15CURB_N59_s43 td1_coco_V6c1fK64apG0PSLT10W15CURB_N59_s44
      td1_nus_V6fK64apG0PSCURB_N59_s42 td1_nus_V6fK64apG0PSCURB_N59_s43 td1_nus_V6fK64apG0PSCURB_N59_s44
      td1_flickr_V6fK64apG0PSCURB_N59_s42 td1_flickr_V6fK64apG0PSCURB_N59_s43 td1_flickr_V6fK64apG0PSCURB_N59_s44)
pins() { ( cd $T && timeout --kill-after=30 1800 sha256sum -c --quiet $PINS ) || { echo "[t2ct-curb] pins broken (or the check timed out)"; return 1; }; }
filesha() { timeout --kill-after=10 120 sha256sum -- "$1" | cut -c1-64; }
floor() { local dfo dfrc fm; dfo=$(timeout 60 df -k --output=avail /home); dfrc=$?
  [ "$dfrc" -eq 0 ] || { echo "[t2ct-curb] df failed (rc $dfrc)"; return 1; }
  fm=$(printf '%s\n' "$dfo" | tail -1 | tr -d ' ')
  [[ "$fm" =~ ^[0-9]+$ ]] || { echo "[t2ct-curb] df value '$fm' not numeric"; return 1; }
  [ $((fm / 1024)) -ge $FLOOR_MIB ] || { echo "[t2ct-curb] /home free $((fm / 1024)) MiB < $FLOOR_MIB"; return 1; }; }
gpuvalid() { local VALID g; declare -A SEEN; VALID=$(timeout 60 nvidia-smi --query-gpu=index --format=csv,noheader) || { echo "[t2ct-curb] GPU index query failed"; return 7; }
  for g in "$@"; do [[ "$g" =~ ^[0-9]+$ ]] && echo "$VALID" | tr -d ' ' | grep -qx "$g" || { echo "[t2ct-curb] not a GPU index: $g"; return 2; }
    [ -z "${SEEN[$g]:-}" ] || { echo "[t2ct-curb] GPU $g given twice"; return 2; }; SEEN[$g]=1; done; return 0; }
gpufree() { local g u apps; apps=$(timeout 60 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "[t2ct-curb] GPU query failed"; return 1; }
  for g in "$@"; do u=$(timeout 60 nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g") && [ -n "$u" ] || { echo "[t2ct-curb] GPU $g query failed"; return 1; }
    echo "$apps" | grep -q "$u" && { echo "[t2ct-curb] GPU $g busy"; return 1; }; done; return 0; }
nodir() { local t; for t in "$@"; do [ "$(ls -d $R/*_${t}+bs+* $WR/*_${t}+bs+* 2>/dev/null | wc -l)" -eq 0 ] || { echo "[t2ct-curb] a run dir for $t exists"; return 1; }; done; }
onedir() { local m; mapfile -t m < <(ls -d $R/*_$1$SUF 2>/dev/null); [ ${#m[@]} -eq 1 ] || { echo "[t2ct-curb] run dir for $1: ${#m[@]}" >&2; return 1; }; echo "${m[0]}"; }
size_ok() { local p=$1 cap=$2 out rc b; out=$(timeout --kill-after=30 300 du -sb -- "$p"); rc=$?; b=$(printf '%s' "$out" | cut -f1)
  [ $rc -eq 0 ] && [[ "$b" =~ ^[0-9]+$ ]] || { echo "[t2ct-curb] size of $p not measurable (du rc $rc, '$b')"; return 1; }
  echo "[t2ct-curb] size $p = $b B (cap $cap)"; echo "$b	$p" >> $OUT/sizes.tsv; [ "$b" -le "$cap" ] || { echo "[t2ct-curb] $p over the cap (kept)"; return 1; }; }
# cell <gpu> <uuid> <tag> <timeout s>
cell() { local g=$1 u=$2 t=$3 tmo=$4 CMD rc s0 s1; CMD=$(cat $T/cmds/$t.cmd) || return 1; s0=$(date +%s)
  ( echo "GPU=$g UUID=$u"; echo "CMD=$CMD"; cd $WT; date
    timeout --kill-after=60 "$tmo" env -u PYTHONPATH -u POSTBIO_DUMP CUDA_VISIBLE_DEVICES="$g" GDNA_NUM_SEMANTIC_PARTS=5 $TRAIN_PY ${CMD#python }; rc=$?
    echo "rc=$rc"; date; exit "$rc" ) > $OUT/$t.log 2>&1; rc=$?; s1=$(date +%s)
  echo "$rc|$t" >> $OUT/cells.txt
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$t" "$g" "$u" "$(date -d @$s0 '+%F %T')" "$(date -d @$s1 '+%F %T')" $((s1 - s0)) "$rc" >> $OUT/timings.tsv
  echo "[t2ct-curb] $t rc=$rc $((s1 - s0)) s $(date '+%F %T')"; return "$rc"; }
# queue <gpu> <uuid> <tag:timeout> ...   stops at its first failed cell
queue() { local g=$1 u=$2 x; shift 2; for x in "$@"; do
    cell "$g" "$u" "${x%%:*}" "${x##*:}" || { local y skip=0; for y in "$@"; do [ $skip -eq 1 ] && echo "${y%%:*}" >> $OUT/not_started.txt
        [ "$y" = "$x" ] && skip=1; done; return 1; }; done; return 0; }

ARG=${1:-}; [ $# -eq 1 ] || { echo "usage: run_t2ct_curb.sh \"G0 G1 G2 G3 G4 G5\""; exit 2; }
read -ra G <<< "$ARG"; [ ${#G[@]} -eq 6 ] || { echo "give exactly 6 GPUs"; exit 2; }
[ ! -e $OUT ] || { echo "[t2ct-curb] $OUT exists; runs once"; exit 4; }
pins || exit 3
( cd $T && timeout --kill-after=30 600 env GDNA_NUM_SEMANTIC_PARTS=5 $PY -I gen_t2ct.py --check > /dev/null ) || { echo "[t2ct-curb] construction check failed"; exit 5; }
# gate-1 completion evidence and applied-source identity (bytes first, then content)
[ "$(filesha $G1OK)" = "$G1OK_SHA" ] || { echo "[t2ct-curb] GATE1_OK.json is not the recorded file"; exit 8; }
timeout --kill-after=10 120 $PY -I -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['pass'] is True and d['start_pins_sha256'] == d['pins_sha256'] == sys.argv[2]" $G1OK $G1PIN \
  || { echo "[t2ct-curb] GATE1_OK.json does not record a passed gate 1 with the gate-1 PIN"; exit 8; }
[ "$(filesha $G1ST)" = "$G1ST_SHA" ] && grep -qx 'rc=0' $G1ST || { echo "[t2ct-curb] the gate-1 tmux status is not the recorded rc=0 file"; exit 8; }
[ "$(filesha $APPLIED)" = "$APPLIED_SHA" ] || { echo "[t2ct-curb] POST_APPLY record is not the recorded file"; exit 8; }
( cd $APPLIED_TREE && timeout --kill-after=10 120 sha256sum -c --quiet $APPLIED ) || { echo "[t2ct-curb] the shared tree is not the applied source"; exit 8; }
# G-nest v2: the whole reference set BEFORE any dispatch
mkdir -p $OUT || exit 4
cp $PINS $OUT/PINS_at_start.txt || exit 4
START_PIN_SHA=$(sha256sum $PINS | cut -c1-64) && [ "$(sha256sum $OUT/PINS_at_start.txt | cut -c1-64)" = "$START_PIN_SHA" ] || { echo "[t2ct-curb] start PIN copy failed"; exit 4; }
timeout --kill-after=30 1800 $PY -I $T/check_t2ct_gnest.py preflight --manifest $MAN --manifest_sha $MAN_SHA --out $OUT/gnest_preflight.json \
  > $OUT/gnest_preflight.log 2>&1 || { echo "[t2ct-curb] G-nest preflight FAILED (a reference is missing or changed): zero cells started"; exit 9; }
# the runner's 9 tags = the manifest's curb tags; no argument path of the nine commands may resolve into /data
timeout --kill-after=10 120 $PY -I - $T/cmds $MAN "${TAGS[@]}" > $OUT/path_check.log 2>&1 <<'PYEOF' || { echo "[t2ct-curb] a command path resolves into /data, or the tags differ from the manifest (or the check failed)"; exit 5; }
import json, os, shlex, sys
d, man, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
assert len(tags) == 9 and len(set(tags)) == 9
mt = sorted(e["curb_tag"] for e in json.load(open(man))["entries"])
print("manifest curb tags = runner tags:", mt == sorted(tags))
assert mt == sorted(tags), (mt, sorted(tags))
bad = []
for t in tags:
    for tok in shlex.split(open(os.path.join(d, t + ".cmd")).read()):
        if tok.startswith("/") and os.path.realpath(tok).startswith("/data/"):
            bad.append((t, tok, os.path.realpath(tok)))
print("bad:", bad)
sys.exit(1 if bad else 0)
PYEOF
nodir "${TAGS[@]}" || exit 4
floor || exit 6
gpuvalid "${G[@]}"; v=$?; [ $v -eq 0 ] || exit $v
gpufree "${G[@]}" || exit 7
declare -a U; for i in 0 1 2 3 4 5; do U[$i]=$(timeout 60 nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${G[$i]}") && [ -n "${U[$i]}" ] || { echo "[t2ct-curb] GPU ${G[$i]} uuid query failed"; exit 7; }
  printf '%s\t%s\n' "${G[$i]}" "${U[$i]}" >> $OUT/gpu_map.tsv; done
: > $OUT/cells.txt; : > $OUT/not_started.txt; printf 'tag\tgpu\tuuid\tstart\tend\tseconds\trc\n' > $OUT/timings.tsv
echo "[t2ct-curb] start $(date '+%F %T %Z'); pins $START_PIN_SHA; runner $(sha256sum $0 | cut -c1-64); GPUs ${G[*]}"
pids=()
for i in 0 1 2; do ( queue ${G[$i]} ${U[$i]} "${TAGS[$i]}:$TMO_COCO" ) & pids+=($!); done
for i in 3 4 5; do ( queue ${G[$i]} ${U[$i]} "${TAGS[$i]}:$TMO_NUS" "${TAGS[$((i + 3))]}:$TMO_FLICKR" ) & pids+=($!); done
crc=0; for p in "${pids[@]}"; do wait $p || crc=1; done
n0=$(grep -c '^0|' $OUT/cells.txt)
[ $crc -eq 0 ] && [ "$n0" -eq 9 ] && [ "$(wc -l < $OUT/cells.txt)" -eq 9 ] || {
  echo "[t2ct-curb] at least one cell failed (rc 0: $n0 of 9): $(tr '\n' ' ' < $OUT/cells.txt); not started: $(tr '\n' ' ' < $OUT/not_started.txt); no gate read"; exit 10; }
declare -a RD; for i in 0 1 2 3 4 5 6 7 8; do RD[$i]=$(onedir ${TAGS[$i]}) || exit 11; done
timeout --kill-after=30 3600 $PY -I $T/check_t2ct_gnest.py gate --manifest $MAN --manifest_sha $MAN_SHA --logdir $OUT --res $R --wt_res $WR \
  --out $OUT/gnest_gate.json > $OUT/gnest_gate.log 2>&1; grc=$?
size_ok_all() { local i; for i in 0 1 2 3 4 5 6 7 8; do size_ok "${RD[$i]}" $CAP_RUN || return 1; done; size_ok $OUT $CAP_OUT; }
[ $grc -eq 0 ] || { echo "[t2ct-curb] G-nest gate FAILED (rc $grc): see $OUT/gnest_gate.json for the entries NOT ESTABLISHED"
  size_ok_all; pins; exit 15; }
size_ok_all || exit 13
[ "$(sha256sum $PINS | cut -c1-64)" = "$START_PIN_SHA" ] && cmp -s $PINS $OUT/PINS_at_start.txt || { echo "[t2ct-curb] the PIN file changed during the run"; exit 12; }
pins || exit 12
timeout --kill-after=30 300 $PY -I - "$OUT" "$PINS" "$0" "$START_PIN_SHA" "$MAN" "$MAN_SHA" "$G1OK" "$G1ST" "$APPLIED" "${RD[@]}" > $OUT/CURB_OK.log 2>&1 <<'PYEOF' || { echo "[t2ct-curb] record not written"; exit 18; }
import csv, hashlib, json, os, sys
out, pins, runner, start_pin, man, man_sha, g1ok, g1st, applied = sys.argv[1:10]
runs = sys.argv[10:]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
gate = json.load(open(os.path.join(out, "gnest_gate.json")))
pre = json.load(open(os.path.join(out, "gnest_preflight.json")))
timings = list(csv.DictReader(open(os.path.join(out, "timings.tsv")), delimiter="\t"))
rec = {"curb": "T2CT CUR-B 9 + G-nest v2", "pass": gate.get("pass") is True and pre.get("pass") is True and len(timings) == 9
       and all(r["rc"] == "0" for r in timings),
       "entries": {k: v["status"] for k, v in gate["entries"].items()},
       "pins_sha256": sha(pins), "start_pins_sha256": start_pin, "pins_at_start_copy_sha256": sha(os.path.join(out, "PINS_at_start.txt")),
       "runner_sha256": sha(runner), "manifest": [man, sha(man)], "gate1_ok_sha256": sha(g1ok), "gate1_status_sha256": sha(g1st),
       "post_apply_sha256": sha(applied), "gnest_preflight_sha256": sha(os.path.join(out, "gnest_preflight.json")),
       "gnest_gate_sha256": sha(os.path.join(out, "gnest_gate.json")), "timings": timings,
       "gpu_map": open(os.path.join(out, "gpu_map.tsv")).read().splitlines(), "run_dirs": runs,
       "sizes": open(os.path.join(out, "sizes.tsv")).read().splitlines()}
assert rec["pass"], "a gate record is not pass"
assert rec["manifest"][1] == man_sha, "manifest bytes changed"
assert rec["pins_sha256"] == start_pin == rec["pins_at_start_copy_sha256"], "PIN identity differs from the start"
assert len(rec["entries"]) == 9 and all(v == "PASS" for v in rec["entries"].values())
json.dump(rec, open(os.path.join(out, "CURB_OK.json"), "x"), indent=1)
print(json.dumps({k: rec[k] for k in ("pass", "entries", "pins_sha256")}))
PYEOF
echo "[t2ct-curb] curb ok $(date '+%F %T %Z')"; exit 0
