#!/usr/bin/env bash
# Stage CC0 runner: 18 BU0 states, 3 CPU streams (one per dataset), per-state timeout 3600 s, no retry. A state whose output already
# exists is kept only if it was produced by the current cc0.py / cc0_core.py / F1_SETS.json (the Flickr s42 P smoke); else exit 4.
# Then cc0_table.py once. Exit = first failure.
set -uo pipefail
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCC0; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
SI=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSI/out
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 GDNA_NUM_SEMANTIC_PARTS=5 PYTHONHASHSEED=0
cd "$D" && mkdir -p out logs || exit 3
date '+start %F %T'
$PY -B cc0_selftest.py > logs/selftest_run.log 2>&1 || { echo "selftest failed"; exit 5; }
same() { $PY -B -I -c "import json,hashlib,sys
r=json.load(open(sys.argv[1])); h=lambda p: hashlib.sha256(open(p,'rb').read()).hexdigest()
sys.exit(0 if (r['tool_sha256'],r['core_sha256'],r['sets_sha256'])==(h('cc0.py'),h('cc0_core.py'),h('F1_SETS.json')) and r['gates_pass'] else 1)" "$1"; }
stream() {
  local ds=$1
  for s in 42 43 44; do for e in P L; do
    local o=out/cc0_${ds}_s${s}_${e}.json
    if [ -e "$o" ]; then same "$o" && { echo "kept $o (same tool)"; continue; } || { echo "stale $o"; return 4; }; fi
    timeout --kill-after=60 3600 $PY -B cc0.py --si_dir $SI/codes_${ds}_s${s}_${e} --out $o > logs/cc0_${ds}_s${s}_${e}.log 2>&1
    local rc=$?; echo "cc0 $ds s$s $e rc=$rc $(date '+%T')"; [ $rc -eq 0 ] || return $rc
  done; done
}
pids=(); for ds in coco nus flickr; do stream $ds & pids+=($!); done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
n=$(ls out/cc0_*_s4?_?.json 2>/dev/null | wc -l); echo "outputs $n of 18; fail=$fail"
[ $fail -eq 0 ] && [ "$n" -eq 18 ] || exit 10
$PY -B cc0_table.py out > logs/table.log 2>&1; rc=$?; echo "table rc=$rc"; date '+end %F %T'; exit $rc
