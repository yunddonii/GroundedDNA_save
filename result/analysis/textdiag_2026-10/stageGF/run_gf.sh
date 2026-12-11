#!/usr/bin/env bash
# (2026-12-01, user rule "same evaluation for baselines") re-run the four validation-level baseline comparisons with the baseline
# 15-base codes projected by the SAME global-first function as our codes (gf_wrap.py). New outputs only (stageGF/out); the
# earlier default-DP outputs stay as recorded. CPU only. Exit = number of failed steps.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; O=$TD/stageGF/out
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 GDNA_NUM_SEMANTIC_PARTS=5; unset PYTHONPATH
W="$PY -I $TD/stageGF/gf_wrap.py"; NF=$TD/stageSR/baseline/dna_nf; MAN=$NF/manifest/NF_MANIFEST_s42.json
MAN_SHA=9203455b056c640d4d10894ad92099a1e2aee0562c56ba45c158c6cc3df7433a
fail=0; mkdir -p $O/nf_score $O/logs
step() { local n=$1 t=$2; shift 2; echo "[gf] $(date '+%T') $n"; timeout -k 60 $t "$@" > $O/logs/$n.log 2>&1; local rc=$?; echo "[gf] $n rc=$rc"; [ $rc -eq 0 ] || fail=$((fail+1)); return $rc; }
step ldc_qg 3600 $W $O/side_ldc_qg.json $TD/stageLDC/ldc_qg.py $O/LDC_QG_GF_20261201.json && \
  step ldc_table 300 $PY -I $TD/stageLDC/ldc_qg_table.py $O/LDC_QG_GF_20261201.json
step srb_dna 3600 $W $O/side_srb_dna.json $TD/stageSR/baseline/dna/srb_dna_rescore.py --out $O/SRB_DNA_s42_GF.json
for ds in nus flickr; do
  step nf_$ds 3600 $W $O/side_nf_$ds.json $NF/nf_score.py --dataset $ds --manifest $MAN --manifest_sha256 $MAN_SHA \
    --extract_dir $NF/out_20261129/extract --out $O/nf_score/NF_DNA_${ds}_s42.json
done
step nf_table 300 $PY -I $NF/nf_table.py --score_dir $O/nf_score --out $O/NF_DNA_TABLE_GF.md
step figs 3600 $W $O/side_figs.json $TD/stageVIZ/make_figs.py $TD/stageVIZ/out_20261201_gf
echo "[gf] done fail=$fail $(date '+%T')"; exit $fail
