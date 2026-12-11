#!/usr/bin/env bash
# Stage BB real-path checks (2026-11-25; plan_backbone_adaptation v2.1 sections 5.2 / 5.3; supervision audits 07:02 section 5, 07:33 section 4,
# near-recovery completion). CPU only, sequential, one pass, no retry; runs ONLY after the supervision's execution confirmation.
# Uses the existing smoke checkpoints (run roots; no training). Output root out/realpath_20261125 must not exist.
#   1. control   fz_oldcache_control.py on the FZ smoke run root -> FZ_control (old donor-cache path, suffix tensors removed)
#   2. equiv     (positive) real_path_checks.py equiv --fz_dir FZ --control_dir FZ_control: identity stage, then the first validation batch
#                GATE codeword agreement >= .95 (fixed in the plan); whole validation reported as a diagnostic
#   3. neg_cpd   (negative) equiv with --control_dir = the CPD smoke run root (not a control of this FZ): must stop at the identity stage
#   4. neg_vb2   (negative) equiv with --fz_dir = the VB2 smoke run root and the FZ control (a control of ANOTHER source): identity stage
#   5. restore   (positive) real_path_checks.py restore --run_dir VB2: full / repeated / slim restore bit-equal, suffix != pretrained,
#                load hook refuses a missing suffix tensor
#   6. neg_fz    (negative) restore on the FZ run (frozen copy): exactly the "trained suffix differs from pretrained" item must fail
# Every python step runs under stageRA/postbio_score.py --mode BIOG (the scorers' endpoint) except the control builder.
# Exit 0 only if every step meets its pre-declared expectation; SUMMARY.json records rc, seconds, expectation and result per step.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; O=$TD/stageBB; R=/home/yschoi/GroundedDNA/result; RP=$O/out/realpath_20261125
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1"
( cd $O && sha256sum -c --quiet PINS_BB_REALPATH_20261125.txt ) || { echo "realpath pins broken"; exit 3; }
[ ! -e $RP ] || { echo "$RP exists; the real-path checks run once"; exit 4; }
rdir() { local M; mapfile -t M < <(ls -d $R/*_$1+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "rdir $1: ${#M[@]}" >&2; return 1; }; echo "${M[0]}"; }
FZ=$(rdir td1_flickr_V6fK64apG0PSFZSMK_s42) || exit 5; VB2=$(rdir td1_flickr_V6fK64apG0PSVB2SMK_s42) || exit 5
CPD=$(rdir td1_flickr_V6fK64apG0PSCPDSMK_s42) || exit 5
mkdir -p $RP || exit 6; S=$RP/steps.tsv; : > $S
step() {  # step <name> <timeout> <expect: pass | identity_refused | only:<check substring>> <out json or -> -- command...
  local name=$1 tmo=$2 exp=$3 js=$4; shift 5; local t0 rc
  t0=$(date +%s); echo "[realpath] $name start $(date +%T)"
  timeout --kill-after=60 "$tmo" "$@" > $RP/$name.log 2>&1; rc=$?
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$rc" "$(( $(date +%s) - t0 ))" "$exp" "$js" >> $S; echo "[realpath] $name rc=$rc $(( $(date +%s) - t0 ))s"; }
BIOG="$ENVR $PY stageRA/postbio_score.py --mode BIOG -- stageBB/real_path_checks.py"
step control 900 rc0 - -- $ENVR $PY stageBB/fz_oldcache_control.py --ckpt_dir $FZ --out_dir $RP/FZ_control
step equiv 1800 pass $RP/equiv_FZ.json -- $BIOG equiv --fz_dir $FZ --control_dir $RP/FZ_control --out $RP/equiv_FZ.json
step neg_cpd 900 identity_refused $RP/neg_cpd.json -- $BIOG equiv --fz_dir $FZ --control_dir $CPD --out $RP/neg_cpd.json
step neg_vb2 900 identity_refused $RP/neg_vb2.json -- $BIOG equiv --fz_dir $VB2 --control_dir $RP/FZ_control --out $RP/neg_vb2.json
step restore 1800 pass $RP/restore_VB2.json -- $BIOG restore --run_dir $VB2 --out $RP/restore_VB2.json
step neg_fz 1800 "only:trained suffix differs from the verified pretrained blocks" $RP/neg_restore_FZ.json -- $BIOG restore --run_dir $FZ --out $RP/neg_restore_FZ.json
$PY -I - "$S" "$RP/SUMMARY.json" <<'EOF'
import json, sys
rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1]) if l.strip()]
out, ok_all = [], True
for name, rc, secs, exp, js in rows:
    rc = int(rc); d = json.load(open(js)) if js != "-" else None; checks = (d or {}).get("checks", {})
    if exp == "rc0":
        ok = rc == 0
    elif exp == "pass":
        ok = rc == 0 and d is not None and d.get("pass") is True and all(checks.values())
    elif exp == "identity_refused":
        ok = rc == 1 and d is not None and checks.get("identity stage passed (no forward run)") is False and "report" in d and "first_batch" not in (d.get("report") or {})
    else:
        sub = exp.split(":", 1)[1]; failed = [k for k, v in checks.items() if not v]
        ok = rc == 1 and d is not None and len(failed) == 1 and sub in failed[0]
    ok_all &= ok
    out.append({"step": name, "rc": rc, "seconds": int(secs), "expect": exp, "met": ok,
                "failed_checks": [k for k, v in checks.items() if not v] if d else None})
json.dump({"steps": out, "all_expectations_met": ok_all}, open(sys.argv[2], "w"), indent=1)
for o in out:
    print(o)
print("ALL EXPECTATIONS MET" if ok_all else "EXPECTATIONS NOT MET")
sys.exit(0 if ok_all else 1)
EOF
rc=$?; echo "realpath_runs rc=$rc"; exit $rc
