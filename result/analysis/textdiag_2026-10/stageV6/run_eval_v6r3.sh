#!/usr/bin/env bash
# Amendment S-3 (COCO C1 vs C2): wait for the four generation jobs; check the edited pilot_v6_eval.py reproduces eval_r2b_coco.json with default
# arguments; then score r3a (C_other_object) and r3b (C_used_object), the C1-vs-C2 object checks and the person checks.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
V=result/analysis/textdiag_2026-10/stageV6; RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES="
rc=0; t0=$(date +%s)
for j in v6r3a_coco v6r3a_coco_s1 v6r3b_coco v6r3b_coco_s1; do
  until grep -q '^rc=' "$RUNS/$j.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 5400 ] && { echo "TIMEOUT $j"; exit 1; }; sleep 30; done
  grep -q '^rc=0' "$RUNS/$j.status" || { echo "$j rc != 0"; rc=1; }
done
for t in r3a r3b; do for s in pilot pilot_samp1; do n=$(wc -l < $V/pilot/mscoco_axes_v6${t}_$s.shard0of1.jsonl 2>/dev/null || echo 0); echo "$t $s rows $n"; [ "$n" -eq 500 ] || rc=1; done; done
[ $rc -eq 0 ] || { echo "generation incomplete"; exit 1; }
( $ENVR timeout 2400 $PY $V/pilot_v6_eval.py --dataset coco --dir $V/pilot --tag axes_v6r2b --out $V/regress_r2b_coco.json > $V/regress_r2b_coco.log 2>&1; echo "regress rc=$?" ) &
( $ENVR timeout 2400 $PY $V/pilot_v6_eval.py --dataset coco --dir $V/pilot --tag axes_v6r3a --slot2_field C_other_object --out $V/eval_r3a_coco.json > $V/eval_r3a_coco.log 2>&1; echo "eval r3a rc=$?" ) &
( $ENVR timeout 2400 $PY $V/pilot_v6_eval.py --dataset coco --dir $V/pilot --tag axes_v6r3b --slot2_field C_used_object --out $V/eval_r3b_coco.json > $V/eval_r3b_coco.log 2>&1; echo "eval r3b rc=$?" ) &
( $ENVR timeout 2400 $PY $V/s3_object_checks.py --dir $V/pilot --out $V/object_checks_r3.json > $V/object_checks_r3.log 2>&1; echo "objects rc=$?" ) &
( $ENVR timeout 2400 $PY $V/s2_person_checks.py --dir $V/pilot --tags axes_v6r2b,axes_v6r3a,axes_v6r3b --out $V/person_checks_r3.json > $V/person_checks_r3.log 2>&1; echo "person rc=$?" ) &
wait
$PY - <<'PYEOF' || rc=1
import json
a = json.load(open("result/analysis/textdiag_2026-10/stageV6/regress_r2b_coco.json")); b = json.load(open("result/analysis/textdiag_2026-10/stageV6/eval_r2b_coco.json"))
same = json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
print("edited pilot_v6_eval.py with default arguments reproduces eval_r2b_coco.json:", same)
raise SystemExit(0 if same else 1)
PYEOF
for f in eval_r3a_coco.json eval_r3b_coco.json object_checks_r3.json person_checks_r3.json; do [ -s $V/$f ] || { echo "missing $f"; rc=1; }; done
echo "outputs: $(ls $V/eval_r3a_coco.json $V/eval_r3b_coco.json $V/object_checks_r3.json $V/person_checks_r3.json 2>/dev/null | wc -l) of 4"
exit "$rc"
