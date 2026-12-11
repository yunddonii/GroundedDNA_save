#!/usr/bin/env bash
X=/tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/sb_attr; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
pids=()
for v in pre post; do
  ( cd $X/$v && env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 timeout 1800 $PY -m pytest -q -p no:cacheprovider --continue-on-collection-errors tests/test_phase3_select_n.py tests/test_phase3_selection_matrix.py tests/test_cache_provenance_gate.py > $X/$v.log 2>&1; echo "rc=$?" >> $X/$v.log ) & pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
for v in pre post; do grep -E '^(FAILED|ERROR)' $X/$v.log | sed 's/ - .*//' | sort > $X/$v.failed; echo "$v: $(tail -2 $X/$v.log | tr '\n' ' ') failed=$(wc -l < $X/$v.failed)"; done
diff $X/pre.failed $X/post.failed > $X/prepost.diff; echo "pre-vs-post failed-set diff lines: $(wc -l < $X/prepost.diff)"
