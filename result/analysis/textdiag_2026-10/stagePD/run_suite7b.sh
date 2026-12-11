#!/usr/bin/env bash
# suite7b (addendum I/J source): full pytest on the worktree, then the sandboxed mutant battery. Bounded.
cd /home/yschoi/gdna_textdiag || exit 90
S=result/analysis/textdiag_2026-10/stagePD; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
sha256sum model_siglip2.py loss_siglip2.py train_siglip2.py config.py tests/test_free_router.py tests/test_codeword_codon_bijection_k64.py tests/test_codon_head_structure.py > $S/suite7b_source_before.txt
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 timeout 2700 $PY -m pytest -q -p no:cacheprovider tests/ > $S/suite7b.log 2>&1; rc=$?
grep '^FAILED' $S/suite7b.log | sed 's/ - .*//' | sort > $S/suite7b_failed.txt
tail -1 $S/suite7b.log > $S/suite7b_summary.txt
comm -23 $S/suite7b_failed.txt $S/known_sorted.txt > $S/suite7b_new_failures.txt
sha256sum -c --quiet $S/suite7b_source_before.txt > $S/suite7b_source_after.txt 2>&1; src=$?
echo "suite rc=$rc new_failures=$(wc -l < $S/suite7b_new_failures.txt) source_unchanged_rc=$src"
timeout 2400 $PY $S/mutants_pd.py > $S/mutants7b.log 2>&1; mrc=$?
tail -1 $S/mutants7b.log
[ ! -s $S/suite7b_new_failures.txt ] && [ $src -eq 0 ] && [ $mrc -eq 0 ]; rc2=$?
echo "run_suite7b rc=$rc2"; exit $rc2
