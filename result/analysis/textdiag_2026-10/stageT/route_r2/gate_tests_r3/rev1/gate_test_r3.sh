#!/usr/bin/env bash
# Gate tests for run_terminal_parallel_r3.sh on scratch copies only. The real runner is never invoked with an APPROVAL_FILE.
# Copies: "approve " -> "TESTONLY " in the three line templates (so no real approval line is ever written), x() only records and
# simulates (mkdir/mv run on scratch paths; encoder calls create fake outputs in scratch; dd/fincore/python/scorer never run),
# OUT/PAR/L64/LOGD/INPUTS point into scratch.
set -u
T=$(cd "$(dirname "$0")" && pwd); REAL=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT/route_r2/run_terminal_parallel_r3.sh
INR=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/official_evaluation_ready_inputs_20261106.json
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
fails=0; ok() { echo "PASS $1"; }; bad() { echo "FAIL $1"; fails=$((fails + 1)); }
mkcopy() {  # $1 = copy path, $2 = sim dir, $3 = extra sed (optional)
  local inj
  inj="OUT=$2/codes_terminal_coco; PAR=$2/parts; L64=$2/l64; LOGD=$2/logs; INPUTS=$T/inputs_scratch.json\n"
  inj+="x() { echo \"WOULD RUN: \$*\" >> $2/would_run.txt; case \"\$1\" in mkdir|mv) \"\$@\";; esac\n"
  inj+="  if [[ \"\$*\" == *dense_test_codes.py* ]]; then local a=(\"\$@\") i od run nm; for ((i=0;i<\${#a[@]};i++)); do [ \"\${a[\$i]}\" = --out_dir ] \&\& od=\${a[\$((i+1))]}; [ \"\${a[\$i]}\" = --runs ] \&\& run=\${a[\$((i+1))]}; done\n"
  inj+="    nm=\"\$(basename \$(dirname \$(dirname \$run)))__e044\"; mkdir -p \$od/\$nm; echo fake > \$od/\$nm/extract_query.npz; echo fake > \$od/\$nm/extract_db.npz; fi; }"
  local ex=(); [ -n "${3:-}" ] && ex=(-e "$3")
  sed -e "s~^x() {.*~$inj~" -e 's/"approve official_access /"TESTONLY official_access /' -e 's/"approve parallel_encode /"TESTONLY parallel_encode /' \
      -e 's/"approve r2 /"TESTONLY r2 /' "${ex[@]}" $REAL > $1
  grep -q '^OUT=.*sim' $1 || grep -q "^OUT=$2" $1 || { echo "copy injection failed"; exit 9; }
  grep -c '"approve ' $1 | grep -qx 0 || { echo "copy still has approve templates"; exit 9; }
  mkdir -p $2; : > $2/would_run.txt; }
# scratch inputs: the real R2 argv with only the two output paths moved into scratch
$PY - "$INR" "$T/inputs_scratch.json" "$T/r2out" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
for r in d["R2"]:
    o = sys.argv[3] + "/" + r["output"].split("/")[-1]; a = r["command_argv"]; a[a.index("--out") + 1] = o; r["output"] = o
json.dump(d, open(sys.argv[2], "w"), indent=1)
EOF
rm -rf $T/sim* $T/r2out; mkdir -p $T/r2out
PLAN=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/terminal_evaluation_plan_20261102.txt
A2=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT/route_r2/AMENDMENT_TERMINAL_STORAGE_20261105.md
A3=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT/route_r2/AMENDMENT_PARALLEL_ENCODE_20261108.md
s() { sha256sum $1 | cut -d' ' -f1; }
LO="TESTONLY official_access plan=$(s $PLAN) amendment=$(s $A2)"; LP="TESTONLY parallel_encode plan=$(s $PLAN) amendment=$(s $A3)"; LR="TESTONLY r2 inputs=$(s $T/inputs_scratch.json)"

# T1 no approval file: every official phase refuses (exit 3) and nothing is executed
mkcopy $T/c1.sh $T/sim1
for ph in encode6 r2 score all; do (unset APPROVAL_FILE; bash $T/c1.sh $ph > $T/t1_$ph.out 2>&1); rc=$?
  [ $rc -eq 3 ] && [ ! -s $T/sim1/would_run.txt ] && ok "T1 $ph refuses rc 3, nothing run" || bad "T1 $ph rc $rc"; done
# T2 wrong plan digest in every line
printf '%s\n' "${LO/plan=/plan=0}" "${LP/plan=/plan=0}" "TESTONLY r2 inputs=0" > $T/ap_wrong.txt
for ph in encode6 r2 score all; do APPROVAL_FILE=$T/ap_wrong.txt bash $T/c1.sh $ph > $T/t2_$ph.out 2>&1; rc=$?
  [ $rc -eq 3 ] && [ ! -s $T/sim1/would_run.txt ] && ok "T2 $ph wrong line refuses" || bad "T2 $ph rc $rc"; done
# T3 only the r2 official line: encode6 and all refuse (no parallel_encode line); r2 refuses (no r2 line)
printf '%s\n' "$LO" > $T/ap_off_only.txt
for ph in encode6 r2 all; do APPROVAL_FILE=$T/ap_off_only.txt bash $T/c1.sh $ph > $T/t3_$ph.out 2>&1; rc=$?
  [ $rc -eq 3 ] && [ ! -s $T/sim1/would_run.txt ] && ok "T3 $ph refuses without its own line" || bad "T3 $ph rc $rc"; done
# T4 all three lines, phase all: simulated full pass
printf '%s\n' "$LO" "$LP" "$LR" > $T/ap_all.txt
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
# T4b: final code dir names equal the names the r2 score phase derives (cdir=$OUT/$(basename $(dirname $(dirname e044)))__e044)
exp=$(for t in td1_coco_V6c1fK64apG0PSLT10W15RF td1_coco_S2cK64G0OFFW15RF; do for sd in 42 43 44; do ls -d /data/yschoi/gdna_terminal_route/result/*_${t}_N44_s$sd+bs+64+e+60+proj_lr+0.001; done; done | xargs -n1 basename | sed 's/$/__e044/' | sort)
got=$(ls $T/sim4/codes_terminal_coco | sort); [ "$exp" = "$got" ] && ok "T4b code dir names match the r2 score layout" || bad "T4b names"
# T4c: R2 argv = the real prepared argv except the scratch output path
$PY - "$INR" "$W" "$T/r2out" <<'EOF' && ok "T4c R2 argv verbatim (output path moved to scratch only)" || bad "T4c"
import json, sys
d = json.load(open(sys.argv[1])); w = [l for l in open(sys.argv[2]) if "terminal_compare.py" in l]
for r in d["R2"]:
    a = list(r["command_argv"]); a[a.index("--out") + 1] = sys.argv[3] + "/" + r["output"].split("/")[-1]
    want = "WOULD RUN: timeout 7200 " + " ".join(a) + "\n"
    assert want in w, (r["dataset"], want[:200])
EOF
# T4d: full encode command = the r2 encode command with one run and its own out_dir
grep "dense_test_codes.py" $W | grep -v -- "--limit 64" | head -1 > $T/t4d_line.txt
grep -q "env -u PYTHONPATH OMP_NUM_THREADS=4 GDNA_NUM_SEMANTIC_PARTS=5 CUDA_VISIBLE_DEVICES=[0-9] timeout 28800 /home/yschoi/.conda/envs/dna_hashing/bin/python /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT/dense_test_codes.py --mode encode --workers 16 --runs /data/yschoi/gdna_terminal_route/result/[^ ]*/epoch_ckpt/e044 --out_dir $T/sim4/parts/[^ ]*_s4[234]$" $T/t4d_line.txt \
  && ok "T4d encode argv as r2 (one run, own out_dir)" || bad "T4d"
# T5 existing output dir -> refusal before anything runs
mkcopy $T/c5.sh $T/sim5; mkdir -p $T/sim5/codes_terminal_coco
APPROVAL_FILE=$T/ap_all.txt bash $T/c5.sh encode6 > $T/t5.out 2>&1; rc=$?
[ $rc -eq 1 ] && grep -q "already exists" $T/t5.out && [ ! -s $T/sim5/would_run.txt ] && ok "T5 refuses an existing output dir" || bad "T5 rc $rc"
# T6 only 5 idle GPUs -> refusal
mkcopy $T/c6.sh $T/sim6 's/^freeg() {.*/freeg() { echo 0; echo 1; echo 2; echo 3; echo 4; }/'
sed -i '/^  nvidia-smi --query-compute-apps/d' $T/c6.sh
APPROVAL_FILE=$T/ap_all.txt bash $T/c6.sh encode6 > $T/t6.out 2>&1; rc=$?
[ $rc -eq 1 ] && grep -q "6 idle GPUs needed (found 5)" $T/t6.out && [ ! -s $T/sim6/would_run.txt ] && ok "T6 refuses with 5 idle GPUs" || bad "T6 rc $rc"
# T7 an encoder failure -> no score, runner non-zero
mkcopy $T/c7.sh $T/sim7
sed -i 's|^  if \[\[ "\$\*" == \*dense_test_codes.py\* \]\]; then|  if [[ "$*" == *dense_test_codes.py* \&\& "$*" == *s43* \&\& "$*" != *limit* ]]; then return 1; fi; if [[ "$*" == *dense_test_codes.py* ]]; then|' $T/c7.sh
APPROVAL_FILE=$T/ap_all.txt bash $T/c7.sh all > $T/t7.out 2>&1; rc=$?
[ $rc -ne 0 ] && ! grep -q "run_terminal_coco_r2.sh score" $T/sim7/would_run.txt && grep -q "full encode failed" $T/t7.out && ok "T7 encoder failure stops before score, rc $rc" || bad "T7 rc $rc"
# M1 mutant: need() disabled -> T1 must stop refusing (proves T1 can fail)
mkcopy $T/m1.sh $T/simm1 's/^need() {.*/need() { :; }/'
(unset APPROVAL_FILE; bash $T/m1.sh score > $T/m1.out 2>&1); rc=$?
[ $rc -ne 3 ] && ok "M1 mutant detected (need disabled -> no refusal, rc $rc)" || bad "M1 not detected"
rm -f $T/ap_*.txt                     # no approval-style file is left behind, even TESTONLY ones
echo "gate tests: $fails failure(s)"; exit $fails
