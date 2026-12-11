#!/usr/bin/env bash
# Gate tests for run_nus_r2_recovery.sh on scratch copies only. The real wrapper is never given an APPROVAL_FILE.
# Copies: "approve " -> "TESTONLY " in the line template; x() only records "WOULD RUN" and returns $SIM_RC; OUTX, logs and INPUTS point
# into scratch; the process pattern carries a per-test tag so only this test's dummy processes match. pins() runs for real (read-only).
set -u
T=$(cd "$(dirname "$0")" && pwd); REAL=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT/route_r2/run_nus_r2_recovery.sh
INR=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/official_evaluation_ready_inputs_20261106.json
PLAN=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/terminal_evaluation_plan_20261102.txt
DOC=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT/route_r2/RECOVERY_NUS_R2_20261109.md
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
fails=0; ok() { echo "PASS $1"; }; bad() { echo "FAIL $1"; fails=$((fails + 1)); }
rm -rf $T/sim* $T/c*.sh $T/m*.sh $T/*.out $T/out; mkdir -p $T/out
$PY - "$INR" "$T/inputs_scratch.json" "$T/out" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
for r in d["R2"]:
    o = sys.argv[3] + "/" + r["output"].split("/")[-1]; a = r["command_argv"]; a[a.index("--out") + 1] = o; r["output"] = o
json.dump(d, open(sys.argv[2], "w"), indent=1)
EOF
s() { sha256sum $1 | cut -d' ' -f1; }
LN="TESTONLY nus_r2_recovery plan=$(s $PLAN) inputs=$(s $T/inputs_scratch.json) recovery=$(s $DOC)"; printf '%s\n' "$LN" > $T/ap.txt
printf '%s\n' "${LN/plan=/plan=0}" > $T/ap_wrong.txt
mkcopy() {  # $1 copy, $2 sim dir, $3 tag; creates the original log unless $4 = nolog
  local inj="OUTX=$T/out/terminal_compare_nus.json; LOGD=$2/logs; OLOG=\$LOGD/r2_NUSWIDE.log; RLOG=\$LOGD/r2_NUSWIDE_recovery.log; RSTAT=\$LOGD/r2_NUSWIDE_recovery.status; MARK=\$LOGD/r2_NUSWIDE_recovery.attempt; INPUTS=$T/inputs_scratch.json; NUSPAT='[t]erminal_compare.py.*--dataset NUSWIDE.*$3'\nx() { echo \"WOULD RUN: \$*\" >> $2/would_run.txt; return \${SIM_RC:-0}; }"
  sed -e "s~^x() {.*~$inj~" -e 's/"approve nus_r2_recovery /"TESTONLY nus_r2_recovery /' $REAL > $1
  grep -q "^OUTX=$T/out" $1 && ! grep -q '"approve ' $1 || { echo "copy injection failed"; exit 9; }
  rm -rf $2; mkdir -p $2/logs; : > $2/would_run.txt; [ "${4:-}" = nolog ] || echo "original attempt log" > $2/logs/r2_NUSWIDE.log; }
ran() { [ -s $1/would_run.txt ]; }
# R1 no approval file / R2 wrong line -> rc 3, nothing run, no marker
mkcopy $T/c1.sh $T/sim1 TAG1
(unset APPROVAL_FILE; bash $T/c1.sh run > $T/r1.out 2>&1); rc=$?
[ $rc -eq 3 ] && ! ran $T/sim1 && [ ! -e $T/sim1/logs/r2_NUSWIDE_recovery.attempt ] && ok "R1 no approval file: rc 3, nothing run" || bad "R1 rc $rc"
APPROVAL_FILE=$T/ap_wrong.txt bash $T/c1.sh run > $T/r2.out 2>&1; rc=$?
[ $rc -eq 3 ] && ! ran $T/sim1 && ok "R2 wrong line: rc 3, nothing run" || bad "R2 rc $rc"
# R3 output present (partial) -> refuse, file untouched
mkcopy $T/c3.sh $T/sim3 TAG3; echo '{"partial' > $T/out/terminal_compare_nus.json; h0=$(s $T/out/terminal_compare_nus.json)
APPROVAL_FILE=$T/ap.txt bash $T/c3.sh run > $T/r3.out 2>&1; rc=$?
[ $rc -eq 1 ] && grep -q "exists; review it" $T/r3.out && ! ran $T/sim3 && [ "$(s $T/out/terminal_compare_nus.json)" = "$h0" ] && ok "R3 existing (partial) output refused and left untouched" || bad "R3 rc $rc"
rm -f $T/out/terminal_compare_nus.json
# R4 a NUS comparator process alive -> refuse
mkcopy $T/c4.sh $T/sim4 TAG4
bash -c 'exec -a "python terminal_compare.py --ours_on x --dataset NUSWIDE --out y TAG4" sleep 60' & dp=$!; sleep 1
APPROVAL_FILE=$T/ap.txt bash $T/c4.sh run > $T/r4.out 2>&1; rc=$?; kill $dp 2>/dev/null; wait $dp 2>/dev/null
[ $rc -eq 1 ] && grep -q "still alive" $T/r4.out && ! ran $T/sim4 && [ ! -e $T/sim4/logs/r2_NUSWIDE_recovery.attempt ] && ok "R4 live NUS process refused, nothing run" || bad "R4 rc $rc"
# R5 attempt marker present -> refuse
mkcopy $T/c5.sh $T/sim5 TAG5; echo old > $T/sim5/logs/r2_NUSWIDE_recovery.attempt
APPROVAL_FILE=$T/ap.txt bash $T/c5.sh run > $T/r5.out 2>&1; rc=$?
[ $rc -eq 1 ] && grep -q "one recovery attempt only" $T/r5.out && ! ran $T/sim5 && ok "R5 earlier attempt marker refused" || bad "R5 rc $rc"
# R6 recovery pin broken -> refuse
echo "0000000000000000000000000000000000000000000000000000000000000000  $REAL" > $T/rpins_bad.txt
mkcopy $T/c6.sh $T/sim6 TAG6; sed -i "s~^pins() {~RPINS=$T/rpins_bad.txt; pins() {~" $T/c6.sh
APPROVAL_FILE=$T/ap.txt bash $T/c6.sh run > $T/r6.out 2>&1; rc=$?
[ $rc -eq 1 ] && grep -q "recovery pin broken" $T/r6.out && ! ran $T/sim6 && ok "R6 broken recovery pin refused" || bad "R6 rc $rc"
# R7 simulated pass: exact argv under timeout -k 120 28800, marker before child, status rc=0, exit 0
mkcopy $T/c7.sh $T/sim7 TAG7
APPROVAL_FILE=$T/ap.txt bash $T/c7.sh run > $T/r7.out 2>&1; rc=$?
$PY - "$T/inputs_scratch.json" "$T/sim7/would_run.txt" <<'EOF' && a7=1 || a7=0
import json, sys
a = [r["command_argv"] for r in json.load(open(sys.argv[1]))["R2"] if r["dataset"] == "NUSWIDE"][0]
w = open(sys.argv[2]).read().splitlines(); assert w == ["WOULD RUN: timeout -k 120 28800 " + " ".join(a)], w[:1]
EOF
[ $rc -eq 0 ] && [ $a7 -eq 1 ] && grep -qx "rc=0 start=.* seconds=[0-9]*" $T/sim7/logs/r2_NUSWIDE_recovery.status && [ -s $T/sim7/logs/r2_NUSWIDE_recovery.attempt ] \
  && ok "R7 simulated pass: one child = fixed NUS argv under timeout -k 120 28800; marker + status rc=0" || bad "R7 rc $rc a7 $a7"
# R8 exact child status propagates (124 and 137)
for code in 124 137; do mkcopy $T/c8.sh $T/sim8 TAG8
  SIM_RC=$code APPROVAL_FILE=$T/ap.txt bash $T/c8.sh run > $T/r8_$code.out 2>&1; rc=$?
  [ $rc -eq $code ] && grep -q "^rc=$code " $T/sim8/logs/r2_NUSWIDE_recovery.status && ok "R8 child rc $code recorded and returned" || bad "R8 $code rc $rc"; done
# R9 a second invocation after a completed attempt refuses (one attempt)
: > $T/sim7/would_run.txt; APPROVAL_FILE=$T/ap.txt bash $T/c7.sh run > $T/r9.out 2>&1; rc=$?
[ $rc -eq 1 ] && grep -q "one recovery attempt only" $T/r9.out && ! ran $T/sim7 && ok "R9 second invocation refused" || bad "R9 rc $rc"
# R10 original log missing -> refuse
mkcopy $T/c10.sh $T/sim10 TAG10 nolog
APPROVAL_FILE=$T/ap.txt bash $T/c10.sh run > $T/r10.out 2>&1; rc=$?
[ $rc -eq 1 ] && grep -q "original attempt's log" $T/r10.out && ! ran $T/sim10 && ok "R10 missing original log refused" || bad "R10 rc $rc"
# R11 two concurrent invocations, both past the preflight before either takes the marker (sleep 2 inserted after preflight in the copy):
# exactly one child starts; the other refuses on the exclusive marker
mkcopy $T/c11.sh $T/sim11 TAG11; sed -i 's/^  need "\$L_REC"; preflight$/  need "$L_REC"; preflight; sleep 2/' $T/c11.sh; grep -q 'preflight; sleep 2$' $T/c11.sh || { echo "R11 edit failed"; exit 9; }
APPROVAL_FILE=$T/ap.txt bash $T/c11.sh run > $T/r11a.out 2>&1 & p1=$!; APPROVAL_FILE=$T/ap.txt bash $T/c11.sh run > $T/r11b.out 2>&1 & p2=$!
wait $p1; ra=$?; wait $p2; rb=$?; n11=$(grep -c "WOULD RUN" $T/sim11/would_run.txt); both=$(grep -l "preflight\|start:" $T/r11a.out $T/r11b.out | wc -l)
[ $n11 -eq 1 ] && [ $((ra + rb)) -eq 1 ] && cat $T/r11a.out $T/r11b.out | grep -q "could not create .* exclusively" && [ -s $T/sim11/logs/r2_NUSWIDE_recovery.attempt ] \
  && ok "R11 concurrent invocations: 1 child started, the other refused on the exclusive marker (rc $ra / $rb)" || bad "R11 children $n11 rc $ra / $rb"
# Mutants (whole condition disabled; each must make a test above fail)
mkcopy $T/m1.sh $T/simm1 TAGM1; sed -i 's/^  pgrep -af "\$NUSPAT" > \/dev\/null && .*/  :/' $T/m1.sh; grep -q 'pgrep -af "$NUSPAT" > /dev/null' $T/m1.sh && { echo "M1 edit failed"; exit 9; }
bash -c 'exec -a "python terminal_compare.py --dataset NUSWIDE TAGM1" sleep 60' & dp=$!; sleep 1
APPROVAL_FILE=$T/ap.txt bash $T/m1.sh run > $T/m1.out 2>&1; kill $dp 2>/dev/null; wait $dp 2>/dev/null
ran $T/simm1 && ok "M1 detected (process guard disabled -> child started beside a live NUS process)" || bad "M1 not detected"
# M2 disables the whole one-attempt guard (existence check and the exclusive marker); disabling only the existence check is still
# caught by the exclusive marker (observed on revision 2, recorded in the output below as M2b)
mkcopy $T/m2b.sh $T/simm2b TAGM2B; sed -i 's/^  for f in \$MARK \$RLOG \$RSTAT; do .*/  :/' $T/m2b.sh
APPROVAL_FILE=$T/ap.txt bash $T/m2b.sh run > /dev/null 2>&1; : > $T/simm2b/would_run.txt; APPROVAL_FILE=$T/ap.txt bash $T/m2b.sh run > $T/m2b.out 2>&1
! ran $T/simm2b && grep -q "could not create .* exclusively" $T/m2b.out && ok "M2b existence check alone disabled: second invocation still refused by the exclusive marker" || bad "M2b"
mkcopy $T/m2.sh $T/simm2 TAGM2; sed -i -e 's/^  for f in \$MARK \$RLOG \$RSTAT; do .*/  :/' -e 's/( set -C; printf /( printf /' $T/m2.sh; grep -q 'for f in $MARK $RLOG $RSTAT\|set -C' $T/m2.sh && { echo "M2 edit failed"; exit 9; }
APPROVAL_FILE=$T/ap.txt bash $T/m2.sh run > /dev/null 2>&1; : > $T/simm2/would_run.txt; APPROVAL_FILE=$T/ap.txt bash $T/m2.sh run > $T/m2.out 2>&1
ran $T/simm2 && ok "M2 detected (one-attempt guard disabled -> second child started)" || bad "M2 not detected"
mkcopy $T/m3.sh $T/simm3 TAGM3; sed -i 's/^  { \[ -e "\$OUTX" \] || \[ -L "\$OUTX" \]; } && .*/  :/' $T/m3.sh; grep -q '\[ -e "$OUTX" \]' $T/m3.sh && { echo "M3 edit failed"; exit 9; }
echo '{"partial' > $T/out/terminal_compare_nus.json; APPROVAL_FILE=$T/ap.txt bash $T/m3.sh run > $T/m3.out 2>&1; rm -f $T/out/terminal_compare_nus.json
ran $T/simm3 && ok "M3 detected (output guard disabled -> child started over an existing output)" || bad "M3 not detected"
mkcopy $T/m4.sh $T/simm4 TAGM4; sed -i -e 's/^  need "\$L_REC"; preflight$/  need "$L_REC"; preflight; sleep 2/' -e 's/( set -C; printf /( printf /' $T/m4.sh
grep -q 'set -C' $T/m4.sh && { echo "M4 edit failed"; exit 9; }
APPROVAL_FILE=$T/ap.txt bash $T/m4.sh run > /dev/null 2>&1 & p1=$!; APPROVAL_FILE=$T/ap.txt bash $T/m4.sh run > /dev/null 2>&1 & p2=$!; wait $p1; wait $p2
[ $(grep -c "WOULD RUN" $T/simm4/would_run.txt) -eq 2 ] && ok "M4 detected (marker without noclobber -> 2 concurrent children)" || bad "M4 not detected"
rm -f $T/ap*.txt
echo "gate tests: $fails failure(s)"; exit $fails
