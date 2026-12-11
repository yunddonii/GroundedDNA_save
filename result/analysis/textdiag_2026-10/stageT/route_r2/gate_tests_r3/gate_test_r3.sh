#!/usr/bin/env bash
# Gate tests for run_terminal_parallel_r3.sh (revision 2) on scratch copies only. The real runner is never invoked with an APPROVAL_FILE.
# Copies: "approve " -> "TESTONLY " in the three line templates (so no real approval line is ever written), x() only records and
# simulates (mkdir/mv run on scratch paths; encoder calls create fake outputs in scratch; dd/fincore/python/scorer never run),
# OUT/PAR/L64/LOGD/INPUTS/CGF/CCMP point into scratch. pins() runs for real (read-only sha256 checks).
set -u
T=$(cd "$(dirname "$0")" && pwd); REAL=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT/route_r2/run_terminal_parallel_r3.sh
INR=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/official_evaluation_ready_inputs_20261106.json
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
fails=0; ok() { echo "PASS $1"; }; bad() { echo "FAIL $1"; fails=$((fails + 1)); }
mkcopy() {  # $1 = copy path, $2 = sim dir, $3 = extra sed (optional)
  local inj
  inj="OUT=$2/codes_terminal_coco; PAR=$2/parts; L64=$2/l64; LOGD=$2/logs; INPUTS=$T/inputs_scratch.json; CGF=$2/out/test_terminal_coco_gf.json; CCMP=$2/out/terminal_compare_coco.json\n"
  inj+="x() { echo \"WOULD RUN: \$*\" >> $2/would_run.txt; case \"\$1\" in mkdir|mv) \"\$@\";; esac\n"
  inj+="  if [[ \"\$*\" == *dense_test_codes.py* ]]; then local a=(\"\$@\") i od run nm; for ((i=0;i<\${#a[@]};i++)); do [ \"\${a[\$i]}\" = --out_dir ] \&\& od=\${a[\$((i+1))]}; [ \"\${a[\$i]}\" = --runs ] \&\& run=\${a[\$((i+1))]}; done\n"
  inj+="    nm=\"\$(basename \$(dirname \$(dirname \$run)))__e044\"; mkdir -p \$od/\$nm; echo fake > \$od/\$nm/extract_query.npz; echo fake > \$od/\$nm/extract_db.npz; fi; }"
  local ex=(); [ -n "${3:-}" ] && ex=(-e "$3")
  sed -e "s~^x() {.*~$inj~" -e 's/"approve official_access /"TESTONLY official_access /' -e 's/"approve parallel_encode /"TESTONLY parallel_encode /' \
      -e 's/"approve r2 /"TESTONLY r2 /' "${ex[@]}" $REAL > $1
  grep -q "^OUT=$2" $1 || { echo "copy injection failed"; exit 9; }
  grep -c '"approve ' $1 | grep -qx 0 || { echo "copy still has approve templates"; exit 9; }
  rm -rf $2; mkdir -p $2/out; : > $2/would_run.txt; }
nothing_ran() { [ ! -s $1/would_run.txt ]; }
# scratch inputs: the real R2 argv with only the two output paths moved into scratch
$PY - "$INR" "$T/inputs_scratch.json" "$T/r2out" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
for r in d["R2"]:
    o = sys.argv[3] + "/" + r["output"].split("/")[-1]; a = r["command_argv"]; a[a.index("--out") + 1] = o; r["output"] = o
json.dump(d, open(sys.argv[2], "w"), indent=1)
EOF
rm -rf $T/sim* $T/r2out $T/c*.sh $T/m*.sh $T/*.out; mkdir -p $T/r2out
PLAN=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/terminal_evaluation_plan_20261102.txt
A2=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT/route_r2/AMENDMENT_TERMINAL_STORAGE_20261105.md
A3=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT/route_r2/AMENDMENT_PARALLEL_ENCODE_20261108.md
s() { sha256sum $1 | cut -d' ' -f1; }
LO="TESTONLY official_access plan=$(s $PLAN) amendment=$(s $A2)"; LP="TESTONLY parallel_encode plan=$(s $PLAN) amendment=$(s $A3)"; LR="TESTONLY r2 inputs=$(s $T/inputs_scratch.json)"
printf '%s\n' "$LO" "$LP" "$LR" > $T/ap_all.txt

# T1 no approval file: every official phase refuses (exit 3) and nothing is executed
mkcopy $T/c1.sh $T/sim1
for ph in encode6 r2 score all; do (unset APPROVAL_FILE; bash $T/c1.sh $ph > $T/t1_$ph.out 2>&1); rc=$?
  [ $rc -eq 3 ] && nothing_ran $T/sim1 && ok "T1 $ph refuses rc 3, nothing run" || bad "T1 $ph rc $rc"; done
# T2 wrong plan digest in every line
printf '%s\n' "${LO/plan=/plan=0}" "${LP/plan=/plan=0}" "TESTONLY r2 inputs=0" > $T/ap_wrong.txt
for ph in encode6 r2 score all; do APPROVAL_FILE=$T/ap_wrong.txt bash $T/c1.sh $ph > $T/t2_$ph.out 2>&1; rc=$?
  [ $rc -eq 3 ] && nothing_ran $T/sim1 && ok "T2 $ph wrong line refuses" || bad "T2 $ph rc $rc"; done
# T3 only the r2 official line: encode6 and all refuse (no parallel_encode line); r2 refuses (no r2 line)
printf '%s\n' "$LO" > $T/ap_off_only.txt
for ph in encode6 r2 all; do APPROVAL_FILE=$T/ap_off_only.txt bash $T/c1.sh $ph > $T/t3_$ph.out 2>&1; rc=$?
  [ $rc -eq 3 ] && nothing_ran $T/sim1 && ok "T3 $ph refuses without its own line" || bad "T3 $ph rc $rc"; done
# T4 all three lines, phase all: simulated full pass
mkcopy $T/c4.sh $T/sim4
APPROVAL_FILE=$T/ap_all.txt bash $T/c4.sh all > $T/t4_all.out 2>&1; rc=$?
W=$T/sim4/would_run.txt
nl64=$(grep -c -- "--limit 64" $W); nfull=$(grep "dense_test_codes.py" $W | grep -vc -- "--limit 64"); ndd=$(grep -c " dd if=" $W)
g64=$(grep -- "--limit 64" $W | grep -o "CUDA_VISIBLE_DEVICES=[0-9]" | sort -u | wc -l); gfull=$(grep "dense_test_codes.py" $W | grep -v -- "--limit 64" | grep -o "CUDA_VISIBLE_DEVICES=[0-9]" | sort -u | wc -l)
nruns=$(grep "dense_test_codes.py" $W | grep -v -- "--limit 64" | grep -o -- "--runs [^ ]*" | sort -u | wc -l)
nout=$(ls -d $T/sim4/codes_terminal_coco/*__e044 2>/dev/null | wc -l); nsc=$(grep -c "run_terminal_coco_r2.sh score" $W); nr2=$(grep -c "terminal_compare.py" $W)
echo "T4: rc $rc; dd $ndd; limit64 $nl64 on $g64 GPUs; full $nfull on $gfull GPUs, $nruns distinct runs; final code dirs $nout; score $nsc; R2 $nr2"
[ $rc -eq 0 ] && [ $ndd -eq 10 ] && [ $nl64 -eq 6 ] && [ $g64 -eq 6 ] && [ $nfull -eq 6 ] && [ $gfull -eq 6 ] && [ $nruns -eq 6 ] && [ $nout -eq 6 ] && [ $nsc -eq 1 ] && [ $nr2 -eq 2 ] \
  && ok "T4 simulated pass: 10 warm reads, 6+6 encodes on 6 distinct GPUs, 6 code dirs, 1 score, 2 R2" || bad "T4"
grep -q "preflight complete" $T/t4_all.out && [ $(grep -n "preflight complete" $T/t4_all.out | cut -d: -f1) -lt $(grep -n "warm:" $T/t4_all.out | cut -d: -f1) ] \
  && ok "T4a preflight line printed before the first encode step" || bad "T4a"
# T4b: final code dir names equal the names the r2 score phase derives (cdir=$OUT/$(basename $(dirname $(dirname e044)))__e044)
exp=$(for t in td1_coco_V6c1fK64apG0PSLT10W15RF td1_coco_S2cK64G0OFFW15RF; do for sd in 42 43 44; do ls -d /data/yschoi/gdna_terminal_route/result/*_${t}_N44_s$sd+bs+64+e+60+proj_lr+0.001; done; done | xargs -n1 basename | sed 's/$/__e044/' | sort)
got=$(ls $T/sim4/codes_terminal_coco | sort); [ "$exp" = "$got" ] && ok "T4b code dir names match the r2 score layout" || bad "T4b names"
# T4c: R2 argv = the real prepared argv except the scratch output path, under timeout -k 120 7200
$PY - "$INR" "$W" "$T/r2out" <<'EOF' && ok "T4c R2 argv verbatim (output path moved to scratch only), timeout -k 120 7200" || bad "T4c"
import json, sys
d = json.load(open(sys.argv[1])); w = [l for l in open(sys.argv[2]) if "terminal_compare.py" in l]
for r in d["R2"]:
    a = list(r["command_argv"]); a[a.index("--out") + 1] = sys.argv[3] + "/" + r["output"].split("/")[-1]
    want = "WOULD RUN: timeout -k 120 7200 " + " ".join(a) + "\n"
    assert want in w, (r["dataset"], want[:200])
EOF
# T4d: full encode command = the r2 encode command with one run and its own out_dir
grep "dense_test_codes.py" $W | grep -v -- "--limit 64" | head -1 > $T/t4d_line.txt
grep -q "env -u PYTHONPATH OMP_NUM_THREADS=4 GDNA_NUM_SEMANTIC_PARTS=5 CUDA_VISIBLE_DEVICES=[0-9] timeout -k 120 28800 /home/yschoi/.conda/envs/dna_hashing/bin/python /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT/dense_test_codes.py --mode encode --workers 16 --runs /data/yschoi/gdna_terminal_route/result/[^ ]*/epoch_ckpt/e044 --out_dir $T/sim4/parts/[^ ]*_s4[234]$" $T/t4d_line.txt \
  && ok "T4d encode argv as r2 (one run, own out_dir), timeout -k 120 28800" || bad "T4d"
# T4e: the score phase is wrapped: timeout -k 120 10800 bash <r2 runner> score
grep -qx "WOULD RUN: timeout -k 120 10800 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT/route_r2/run_terminal_coco_r2.sh score" $W \
  && ok "T4e score phase runs under timeout -k 120 10800" || bad "T4e"
# T5 existing output dir -> refusal before anything runs
mkcopy $T/c5.sh $T/sim5; mkdir -p $T/sim5/codes_terminal_coco
APPROVAL_FILE=$T/ap_all.txt bash $T/c5.sh encode6 > $T/t5.out 2>&1; rc=$?
[ $rc -eq 1 ] && grep -q "already exists" $T/t5.out && nothing_ran $T/sim5 && ok "T5 refuses an existing output dir" || bad "T5 rc $rc"
# T6 only 5 idle GPUs -> refusal
mkcopy $T/c6.sh $T/sim6 's/^freeg() {.*/freeg() { echo 0; echo 1; echo 2; echo 3; echo 4; }/'
sed -i '/^  nvidia-smi --query-compute-apps/d' $T/c6.sh
for ph in encode6 all; do APPROVAL_FILE=$T/ap_all.txt bash $T/c6.sh $ph > $T/t6_$ph.out 2>&1; rc=$?
  [ $rc -eq 1 ] && grep -q "6 idle GPUs needed (found 5)" $T/t6_$ph.out && nothing_ran $T/sim6 && ok "T6 $ph refuses with 5 idle GPUs, no R2 started" || bad "T6 $ph rc $rc"; done
# T7 an encoder failure -> no score, runner non-zero, nothing retried
mkcopy $T/c7.sh $T/sim7
sed -i 's|^  if \[\[ "\$\*" == \*dense_test_codes.py\* \]\]; then|  if [[ "$*" == *dense_test_codes.py* \&\& "$*" == *s43* \&\& "$*" != *limit* ]]; then return 1; fi; if [[ "$*" == *dense_test_codes.py* ]]; then|' $T/c7.sh
APPROVAL_FILE=$T/ap_all.txt bash $T/c7.sh all > $T/t7.out 2>&1; rc=$?
nfull7=$(grep "dense_test_codes.py" $T/sim7/would_run.txt | grep -vc -- "--limit 64")
[ $rc -ne 0 ] && ! grep -q "run_terminal_coco_r2.sh score" $T/sim7/would_run.txt && grep -q "full encode failed" $T/t7.out && [ $nfull7 -eq 6 ] \
  && ok "T7 encoder failure stops before score, rc $rc, 6 full encodes (none retried)" || bad "T7 rc $rc full $nfull7"
# T8 stale COCO score output (each of the two) -> score and all refuse before any child
for f in test_terminal_coco_gf.json terminal_compare_coco.json; do
  for ph in score all; do mkcopy $T/c8.sh $T/sim8; echo stale > $T/sim8/out/$f
    APPROVAL_FILE=$T/ap_all.txt bash $T/c8.sh $ph > $T/t8_${ph}_$f.out 2>&1; rc=$?
    [ $rc -eq 1 ] && grep -q "COCO score output .*$f exists" $T/t8_${ph}_$f.out && nothing_ran $T/sim8 && ok "T8 $ph refuses stale $f, nothing run" || bad "T8 $ph $f rc $rc"; done; done
# T9 r3 pin failure -> no official child in any phase (all, r2, encode6, score)
echo "0000000000000000000000000000000000000000000000000000000000000000  $REAL" > $T/pins_bad.txt
mkcopy $T/c9.sh $T/sim9 "s~^pins() {~PINS3=$T/pins_bad.txt; pins() {~"
for ph in all r2 encode6 score; do : > $T/sim9/would_run.txt
  APPROVAL_FILE=$T/ap_all.txt bash $T/c9.sh $ph > $T/t9_$ph.out 2>&1; rc=$?
  [ $rc -eq 1 ] && grep -q "r3 pin broken" $T/t9_$ph.out && nothing_ran $T/sim9 && ok "T9 $ph: pin failure, no child started" || bad "T9 $ph rc $rc"; done
# T10 the second R2 output (Flickr) exists -> r2 and all refuse before any child (including the NUS comparison)
mkcopy $T/c10.sh $T/sim10; echo stale > $T/r2out/terminal_compare_flickr.json
for ph in r2 all; do : > $T/sim10/would_run.txt
  APPROVAL_FILE=$T/ap_all.txt bash $T/c10.sh $ph > $T/t10_$ph.out 2>&1; rc=$?
  [ $rc -eq 1 ] && grep -q "refusing R2: .*terminal_compare_flickr.json exists" $T/t10_$ph.out && nothing_ran $T/sim10 && ok "T10 $ph refuses on the second R2 output, no child started" || bad "T10 $ph rc $rc"; done
rm -f $T/r2out/terminal_compare_flickr.json
# T11 the score wrapper really bounds the phase: a stand-in r2 runner that ignores TERM and sleeps 30 s is killed (timeout 2 s, kill-after 1 s)
printf '#!/usr/bin/env bash\ncase $1 in pins) exit 0;; score) trap "" TERM; sleep 30; echo "stand-in finished (wrapper failed)";; esac\n' > $T/standin_r2.sh
mkcopy $T/c11.sh $T/sim11
sed -i -e "s~^KA=120; SCORE_TO=10800~KA=1; SCORE_TO=2; R2RUN=$T/standin_r2.sh~" -e 's/case "\$1" in mkdir|mv) "\$@";; esac/case "$1" in mkdir|mv) "$@";; timeout) "$@"; return $?;; esac/' $T/c11.sh
grep -q "R2RUN=$T/standin_r2.sh" $T/c11.sh && grep -q 'timeout) "$@"; return $?;;' $T/c11.sh || { echo "T11 copy edit failed"; exit 9; }
t0=$(date +%s); APPROVAL_FILE=$T/ap_all.txt bash $T/c11.sh score > $T/t11.out 2>&1; rc=$?; dt=$(( $(date +%s) - t0 ))
[ $rc -eq 137 ] && [ $dt -lt 15 ] && ! grep -q "stand-in finished" $T/t11.out && ok "T11 score wrapper kills a TERM-ignoring child: rc $rc after ${dt}s" || bad "T11 rc $rc after ${dt}s"
# T12 a refit path that differs from INPUTS -> refusal before anything runs
$PY - "$T/inputs_scratch.json" "$T/inputs_bad.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1])); d["coco_e044_inputs"][4] = d["coco_e044_inputs"][4].replace("_s43+", "_s99+"); json.dump(d, open(sys.argv[2], "w"), indent=1)
EOF
mkcopy $T/c12.sh $T/sim12; sed -i "s~INPUTS=$T/inputs_scratch.json~INPUTS=$T/inputs_bad.json~" $T/c12.sh
APPROVAL_FILE=$T/ap_all.txt bash $T/c12.sh encode6 > $T/t12.out 2>&1; rc=$?
[ $rc -eq 1 ] && grep -q "differs from INPUTS" $T/t12.out && nothing_ran $T/sim12 && ok "T12 refuses a refit path that differs from INPUTS" || bad "T12 rc $rc"
# Mutants (each must make a test above fail; the whole condition is disabled)
# M1 need() disabled -> T1 stops refusing
mkcopy $T/m1.sh $T/simm1 's/^need() {.*/need() { :; }/'
(unset APPROVAL_FILE; bash $T/m1.sh score > $T/m1.out 2>&1); rc=$?
[ $rc -ne 3 ] && ok "M1 detected (need disabled -> no refusal, rc $rc)" || bad "M1 not detected"
# M2 the R2 output check disabled -> T10 r2 starts children
mkcopy $T/m2.sh $T/simm2 's/^  local o; for o in "\${AN\[-1\]}" "\${AF\[-1\]}".*/  :/'
grep -q 'for o in "${AN\[-1\]}"' $T/m2.sh && { echo "M2 edit failed"; exit 9; }
echo stale > $T/r2out/terminal_compare_flickr.json; APPROVAL_FILE=$T/ap_all.txt bash $T/m2.sh r2 > $T/m2.out 2>&1; rc=$?; rm -f $T/r2out/terminal_compare_flickr.json
! nothing_ran $T/simm2 && ok "M2 detected (R2 output check disabled -> $(grep -c terminal_compare.py $T/simm2/would_run.txt) R2 children started)" || bad "M2 not detected"
# M3 coco_out_absent disabled -> T8 score reaches the scorer
mkcopy $T/m3.sh $T/simm3 's/^coco_out_absent() {.*/coco_out_absent() { :; }/'
echo stale > $T/simm3/out/terminal_compare_coco.json; APPROVAL_FILE=$T/ap_all.txt bash $T/m3.sh score > $T/m3.out 2>&1; rc=$?
grep -q "run_terminal_coco_r2.sh score" $T/simm3/would_run.txt && ok "M3 detected (output check disabled -> scorer reached)" || bad "M3 not detected"
# M4 revision-1 ordering restored in `all` (pins + COCO preflight after the R2 fork) -> T9 all starts R2 children
mkcopy $T/m4.sh $T/simm4 "s~^pins() {~PINS3=$T/pins_bad.txt; pins() {~"
sed -i -e 's/^  pins; pre_coco; pre_r2 .*/  pre_r2/' -e 's/^  ( encode_run ); re=\$?/  ( pins; pre_coco; encode_run ); re=$?/' $T/m4.sh
grep -q '^  pre_r2$' $T/m4.sh && grep -q '( pins; pre_coco; encode_run )' $T/m4.sh || { echo "M4 edit failed"; exit 9; }
APPROVAL_FILE=$T/ap_all.txt bash $T/m4.sh all > $T/m4.out 2>&1; rc=$?
[ $(grep -c terminal_compare.py $T/simm4/would_run.txt) -gt 0 ] && ok "M4 detected (revision-1 order -> $(grep -c terminal_compare.py $T/simm4/would_run.txt) R2 children started despite the pin failure, rc $rc)" || bad "M4 not detected"
rm -f $T/ap_*.txt                     # no approval-style file is left behind, even TESTONLY ones
echo "gate tests: $fails failure(s)"; exit $fails
