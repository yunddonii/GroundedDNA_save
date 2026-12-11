#!/usr/bin/env bash
# FIXED-FNE x lambda_text_hash_ntxent .025 pilot (2026-11-04; decision_fixed_w05_completed_fne_next_20261104; PREREGISTRATION.md here).
#   run_th025.sh all "<gpuA> <gpuB>"   2 Flickr N9 cells (B1 BASE .025 via fne_entry --fne off; A1 FNE .025) through stageL/run_queue_main.sh,
#   completion checks, 8 default-path scorer calls on e009, summarize_th025.py. Exits with the failing status. No test / terminal / pin access.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; K=$TD/stageFNE/fixed_th025
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageFNE_th025_20261104; Q=$TD/stageL/run_queue_main.sh; mkdir -p $B $K/out
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl
TA=td1_flickr_V6fK64apG0PSFNELEOTH025_N9_s42; TB=td1_flickr_V6fK64apG0PSTH025_N9_s42
floorm() { local fm; fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -ge "$1" ] || { echo "disk floor: $fm MiB free < $1 MiB at $2"; return 1; }; }
gpufree() { for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" && { echo "GPU $g busy"; return 1; }; done; return 0; }
rdir() { local M; mapfile -t M < <(ls -d $R/*_$1+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "rdir $1: ${#M[@]} dirs" >&2; return 1; }; echo "${M[0]}"; }
score() { local arm=$1 k=$2 t n=flickr25k_base_s42 d o; case $arm in BASE) t=$TB;; FNE) t=$TA;; esac; d=$(rdir $t) || return 1; d=$d/epoch_ckpt/e009; o=$K/out/$arm/$k; mkdir -p $o
  [ -s $o/$n.json ] && return 0
  case $k in
    mideval) timeout 3600 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field C_condition --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $PY stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes v6c --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF --extra_rows_from_caption_file --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $PY stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
export -f rdir score; export PY R C K ENVR REF CAPF TA TB TD
rc=0
case ${1:-} in
all)
  read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 2 ] || { echo "give 2 GPUs"; exit 2; }
  floorm 5000 launch || exit 1; gpufree "${G[@]}" || exit 1
  for t in $TA $TB; do ls -d $R/*_$t+* $TD/../../*_$t+* 2>/dev/null | grep -q . && { echo "run dir for $t already exists"; exit 1; }; done
  bash $Q ${G[0]} $B 3600 $K/cmds/$TB.cmd > $K/out/queue_gpu${G[0]}.log 2>&1 & p1=$!
  bash $Q ${G[1]} $B 3600 $K/cmds/$TA.cmd > $K/out/queue_gpu${G[1]}.log 2>&1 & p2=$!
  wait $p1 || rc=1; wait $p2 || rc=1
  env -u PYTHONPATH $PY - <<'PYEOF' || rc=1
import csv, glob, json, math, os, re
R = "/home/yschoi/GroundedDNA/result"; B = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageFNE_th025_20261104"
TA, TB = os.environ["TA"], os.environ["TB"]; ok = True
for t, mode in ((TB, "off"), (TA, "on")):
    m = glob.glob(f"{R}/*_{t}+bs+64+e+60+proj_lr+0.001"); good = len(m) == 1
    d = m[0] if good else ""
    a = {}
    if good:
        for line in open(d + "/args.txt"):
            mm = re.match(r"^([A-Za-z0-9_]+)-+(.*)$", line.strip())
            if mm: a[mm.group(1)] = mm.group(2)
    want = {"lambda_text_hash_ntxent": "0.025", "text_hash_ntxent_mode": "per_codebook", "text_hash_ntxent_skip_global": "True", "random_seed": "42",
            "stop_after_epoch": "9", "hash_target_mode": "siglip_cos", "use_gumbel_softmax": "False", "num_semantic_parts": "5", "lr_schedule_horizon": "60"}
    bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
    rows = list(csv.DictReader(open(d + "/log.csv"))) if good else []
    fin = all(math.isfinite(float(v)) for r in rows for k, v in r.items() if k.startswith("train_") and v not in ("", None))
    ck = good and os.path.getsize(d + "/epoch_ckpt/e009/model_state_dict.pth") > 0
    en = json.load(open(d + "/fne_entry.json")) if good and os.path.exists(d + "/fne_entry.json") else {}
    ent = en.get("mode") == mode and (en.get("bound") is True if mode == "on" else True)
    st_ok = True
    if mode == "on":
        st = json.load(open(d + "/fne_stats.json")); pe = st["per_epoch"]
        st_ok = sorted(pe, key=int) == [str(e) for e in range(10)] and all(sorted(pe[e]) == ["1", "2", "3", "4"] and all(v["calls"] == 70 for v in pe[e].values()) for e in pe)
    cells = [l.split("|")[0] for l in open(B + "/cells.txt") if l.split("|")[1:2] == [t]] if os.path.exists(B + "/cells.txt") else []
    c_ok = bool(cells) and cells[-1] == "0"
    g = good and not bad and fin and ck and ent and st_ok and c_ok and len(rows) >= 10
    print(f"{t}: dir {good}; args mismatches {bad}; finite {fin}; e009 {ck}; entry {en.get('mode')}/{en.get('bound')}; fne_stats {st_ok}; cell rc0 {c_ok}; log rows {len(rows)} -> {g}")
    ok = ok and g
raise SystemExit(0 if ok else 1)
PYEOF
  [ $rc -eq 0 ] || { echo "training checks failed -> no scoring"; echo "run_th025 all rc=1 $(date '+%F %T')"; exit 1; }
  floorm 4500 scoring || exit 1
  J=$K/jobs.txt; : > $J; for arm in BASE FNE; do for k in mideval decoding near collision; do echo "$arm $k" >> $J; done; done
  xargs -P 8 -L 1 bash -c 'score "$0" "$1"' < $J || rc=1
  for arm in BASE FNE; do for k in mideval decoding near collision; do [ -s $K/out/$arm/$k/flickr25k_base_s42.json ] || { echo "missing $arm $k"; rc=1; }; done; done
  echo "scored: $(ls $K/out/*/*/flickr25k_base_s42.json 2>/dev/null | wc -l) of 8"
  [ $rc -eq 0 ] && { env -u PYTHONPATH $PY $K/summarize_th025.py || rc=1; };;
*) echo "usage: run_th025.sh all \"<gpuA> <gpuB>\""; exit 2;;
esac
echo "run_th025 ${1:-} rc=$rc $(date '+%F %T')"; exit "$rc"
