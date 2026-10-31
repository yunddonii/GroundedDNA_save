#!/usr/bin/env bash
# suite11 (stage V6 source: --text_whiten_per_slot): full pytest on the worktree, then the sandboxed mutant battery. Bounded.
cd /home/yschoi/gdna_textdiag || exit 90
S=result/analysis/textdiag_2026-10/stagePD; V=result/analysis/textdiag_2026-10/stageV6; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
sha256sum model_siglip2.py loss_siglip2.py train_siglip2.py config.py tests/test_free_router.py tests/test_codeword_codon_bijection_k64.py tests/test_codon_head_structure.py tests/test_text_slot_permutation.py models/adapters.py tests/test_text_adapter_form.py tests/test_text_whiten_per_slot.py > $S/suite11_source_before.txt
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 timeout 2700 $PY -m pytest -q -p no:cacheprovider tests/ > $S/suite11.log 2>&1; rc=$?
grep '^FAILED' $S/suite11.log | sed 's/ - .*//' | sort > $S/suite11_failed.txt
tail -1 $S/suite11.log > $S/suite11_summary.txt
comm -23 $S/suite11_failed.txt $S/known_sorted.txt > $S/suite11_new_failures.txt
sha256sum -c --quiet $S/suite11_source_before.txt > $S/suite11_source_after.txt 2>&1; src=$?
echo "suite rc=$rc new_failures=$(wc -l < $S/suite11_new_failures.txt) source_unchanged_rc=$src"
timeout 2400 $PY $V/mutants_w.py > $S/mutants11.log 2>&1; mrc=$?
tail -1 $S/mutants11.log
[ ! -s $S/suite11_new_failures.txt ] && [ $src -eq 0 ] && [ $mrc -eq 0 ]; rc2=$?
echo "run_suite11 rc=$rc2"; exit $rc2
