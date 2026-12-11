#!/usr/bin/env bash
# Stage BB real-path checks (2026-11-25): write PINS_BB_REALPATH_20261125.txt for realpath_runs.sh. Sources = the TRACED set
# (realpath_dev_20261125/trace/realpath_trace_20261125.json: every .py the checks load under the BIOG wrapper, incl. the MAIN parser the
# scorers resolve and dna_utils/args_txt_sign.py loaded by path) + this stage's runner / tools / tests / records; data = the FZ, VB2 and CPD
# smoke run artifacts, the Flickr prefix and donor caches' small files (the [N,197,768] prefix and [N,196,1536] token arrays are covered by
# meta.json + the prefix builder's report, as in PINS_BB) and the verified CLIP snapshot files. Refuses to overwrite.
set -eu
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; O=$TD/stageBB; P=$O/PINS_BB_REALPATH_20261125.txt
R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense
SNAP=/home/yschoi/.cache/huggingface/hub/models--openai--clip-vit-base-patch16/snapshots/57c216476eefef5ab752ec549e440a49ae4ae5f3
T=$O/realpath_dev_20261125/trace/realpath_trace_20261125.json
[ ! -e $P ] || { echo "$P exists"; exit 1; }
{ /home/yschoi/.conda/envs/dna_hashing/bin/python -I -c "import json,sys; [print(f) for f in json.load(open(sys.argv[1]))['files']]" $T | xargs sha256sum
  for f in $T $O/realpath_dev_20261125/trace/trace.log $O/realpath_runs.sh $O/make_realpath_pins.sh $O/trace_realpath_imports.py \
     $O/tests/test_fz_control_runroot.py $O/realpath_dev_20261125/fz_oldcache_control.orig.py $O/realpath_dev_20261125/fz_oldcache_control.dev.py \
     $O/realpath_dev_20261125/fz_oldcache_control_runroot.diff $O/realpath_dev_20261125/mutants_fz_control_runroot.log $O/realpath_dev_20261125/APPLIED_AT.txt \
     $SNAP/config.json $SNAP/pytorch_model.bin; do sha256sum $f; done
  for t in FZ VB2 CPD; do d=$(ls -d $R/*_td1_flickr_V6fK64apG0PS${t}SMK_s42+bs+64+e+60+proj_lr+0.001)
    for f in model_state_dict.pth model_state_dict.pth.runtime.json args.txt config.pt log.csv; do sha256sum $d/$f; done; done
  for d in flickr25k_clip_tokens_s1_v6f_pfx10 flickr25k_clip_tokens_s1_v6f; do
    find $C/$d -maxdepth 1 -type f \( -name 'meta.json' -o -name 'SLOT_MAP.json' -o -name 'image_ids.json' -o -name '*rows.npy' -o -name 'has_text.bool.npy' \
      -o -name 'captions_*.jsonl' -o -name 'text_whiten_*' -o -name 'text_part.f16.npy' -o -name 'visual_global*.f16.npy' \) | sort | xargs sha256sum; done; } > $P
echo "$P: $(wc -l < $P) entries"; ( cd $O && sha256sum -c --quiet $P ) && echo PINS_OK
