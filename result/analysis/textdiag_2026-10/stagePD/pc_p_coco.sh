# s2l sanity on the COCO 5-epoch smoke (2026-10-20): the list modes read C_other_things.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; P=$TD/precheck; O=$S/pc_p; C=/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_s2list
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
SM=$(ls -d /home/yschoi/GroundedDNA/result/*_td1_coco_S2listK64apG0_smoke5_s42+*)/epoch_ckpt/e004; CAP="--caption_file $C/captions_s2v3v5p.jsonl --reference_text_cache $C"
rc=0
nice -n 10 $ENVR $PY $P/global_stratified.py --axes s2l --boot 200 --oracle_mix 0.0 1.0 $CAP --result_dir $SM --out $O/gstrat_s2l.json > $O/gstrat_s2l.log 2>&1 || rc=1
nice -n 10 $ENVR $PY $S/slot_axis_matrix.py --slot2 list --boot 200 --oracle_mix 0.0 1.0 $CAP --result_dir $SM --out $O/matrix_s2l.json > $O/matrix_s2l.log 2>&1 || rc=1
nice -n 10 $ENVR $PY $S/codon_word_decoding.py --slot2_field C_other_things --result_dir $SM --caption_file $C/captions_s2v3v5p.jsonl --out $O/decoding_s2l.json > $O/decoding_s2l.log 2>&1 || rc=1
echo "pc_p_coco rc=$rc"; exit "$rc"
