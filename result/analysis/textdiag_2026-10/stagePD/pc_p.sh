# Positive controls for the addendum-P scorer changes (2026-10-20): default modes reproduce stored outputs; new modes read the new field.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; P=$TD/precheck; O=$S/pc_p; C=/home/yschoi/gdna_cache_dense
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
run() { awk -v a=$1 -v s=$2 '$1=="nus" && $2==a && $3==s {print $4}' $B/eval_runs.txt | head -1; }
OLDCAP="--caption_file $C/nuswide_clip_tokens_s1_s2cap/captions_s2v3.jsonl --reference_text_cache $C/nuswide_clip_tokens_s1_s2cap"
NEWCAP="--caption_file $C/nuswide_clip_tokens_s1_s2cond/captions_s2v3v5d.jsonl --reference_text_cache $C/nuswide_clip_tokens_s1_s2cond"
K=$(run S2cK64apG0_N9 42)/epoch_ckpt/e009; PM=$(run S2cK64apG0P_N9 42)/epoch_ckpt/e004; SM=$(run S2condK64apG0_smoke5 42)/epoch_ckpt/e004
rc=0
nice -n 10 $ENVR $PY $P/global_stratified.py --axes s2 --boot 200 --oracle_mix 0.0 1.0 $OLDCAP --result_dir $K --out $O/gstrat_default.json > $O/gstrat_default.log 2>&1 || rc=1
nice -n 10 $ENVR $PY $S/slot_axis_matrix.py --boot 200 --oracle_mix 0.0 1.0 $OLDCAP --result_dir $PM --out $O/matrix_default.json > $O/matrix_default.log 2>&1 || rc=1
nice -n 10 $ENVR $PY $S/codon_word_decoding.py --result_dir $K --caption_file $C/nuswide_clip_tokens_s1_s2cap/captions_s2v3.jsonl --out $O/decoding_default.json > $O/decoding_default.log 2>&1 || rc=1
nice -n 10 $ENVR $PY $S/diag6/label_code_nmi.py --dataset nus --runs $(run S2cK64apG0_N9 42) $(run S2cK64apG0_N9 43) $(run S2cK64apG0_N9 44) $(run S2cK64G0OFF_N9 42) $(run S2cK64G0OFF_N9 43) $(run S2cK64G0OFF_N9 44) --out $O/labelnmi_default.json > $O/labelnmi_default.log 2>&1 || rc=1
nice -n 10 $ENVR $PY $P/global_stratified.py --axes s2c --boot 200 --oracle_mix 0.0 1.0 $NEWCAP --result_dir $SM --out $O/gstrat_s2c.json > $O/gstrat_s2c.log 2>&1 || rc=1
nice -n 10 $ENVR $PY $S/slot_axis_matrix.py --slot2 condition --boot 200 --oracle_mix 0.0 1.0 $NEWCAP --result_dir $SM --out $O/matrix_s2c.json > $O/matrix_s2c.log 2>&1 || rc=1
nice -n 10 $ENVR $PY $S/codon_word_decoding.py --slot2_field C_condition --result_dir $SM --caption_file $C/nuswide_clip_tokens_s1_s2cond/captions_s2v3v5d.jsonl --out $O/decoding_s2c.json > $O/decoding_s2c.log 2>&1 || rc=1
echo "K=$K PM=$PM SM=$SM" > $O/inputs.txt
echo "pc_p rc=$rc"; exit "$rc"
