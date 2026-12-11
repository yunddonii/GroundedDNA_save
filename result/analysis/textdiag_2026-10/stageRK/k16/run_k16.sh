#!/usr/bin/env bash
# R4K16-3S (2026-11-04; decision_k16_bounded_screen_20261104): the fixed R4 with K = 16 (stageRK/k16/rk_score_k16.py; vs the reviewed rk_score.py
# b91efe73 the only algorithm change is K_OF R4 8 -> 16; diagnostics-only diff in DIAG_DIFF.txt) on ALL nine CURRENT parents of manifest.txt,
# CPU only. Outputs stageRK/k16/out/R4K16/<kind>/<group>_s<seed>.json (no K8 / seed-42 reuse).
#   run_k16.sh parity   one K8 scorer (rk_score_k8parity.py = same diagnostics, K 8) on flickr s43 mideval: numeric fields == the recorded R4
#   run_k16.sh smoke    the first real K16 job (flickr s43 mideval), controls checked
#   run_k16.sh all      the 36 K16 jobs (existing outputs are kept), controls on every log, counts, summarize_k16.py
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; C=/home/yschoi/gdna_cache_dense; K=$TD/stageRK/k16; O=$K/out; M=$K/manifest.txt
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
grp() { case $1 in coco) echo coco_T10W15;; nus) echo nus_base;; flickr25k) echo flickr25k_base;; esac; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
par() { awk -v d=$1 -v s=$2 '$1==d && $2==s {print $3}' $M; }
score() { local tagdir=$1 script=$2 ds=$3 s=$4 k=$5 n d o W; n=$(grp $ds)_s$s; d=$(par $ds $s); [ -n "$d" ] && [ -s $d/model_state_dict.pth ] || { echo "no parent for $ds s$s"; return 1; }
  cfg $ds; o=$O/$tagdir/$k; mkdir -p $o; [ -s $o/$n.json ] && return 0
  W="$PY $K/$script --mode R4 --"
  case $k in
    mideval) timeout 3600 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $W stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $W stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
controls() {  # $1 = glob of logs, $2 = expected count, $3 = expected K
env -u PYTHONPATH $PY - "$1" "$2" "$3" <<'PYEOF'
import glob, json, math, re, sys
pat, want, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); bad = 0; n = 0
for f in sorted(glob.glob(pat)):
    m = re.findall(r'^\[rk\] (\{.*\})$', open(f).read(), re.M); n += 1
    if not m: print("no [rk] line:", f); bad += 1; continue
    s = json.loads(m[-1]); fin = lambda k: s.get(k) is not None and math.isfinite(float(s[k]))
    ok = s.get("mode") == "R4" and s.get("K") == K and s.get("patched_calls", 0) > 0 and s.get("finite_checks", 0) > 0
    ok &= fin("ctrl_maxdiff_vs_premask") and float(s["ctrl_maxdiff_vs_premask"]) <= 1e-5
    ok &= fin("mask_ctrl_maxdiff_vs_current") and float(s["mask_ctrl_maxdiff_vs_current"]) <= 1e-6 and fin("lift_order_maxdiff") and float(s["lift_order_maxdiff"]) <= 1e-6
    ok &= fin("image_routing_mass_min") and float(s["image_routing_mass_min"]) > 0 and fin("empty_row_mass_max")
    if not ok: print("control failed:", f, s); bad += 1
    else: print(f"ok {f.split('/out/')[-1]}: patched {s['patched_calls']}, ctrl {s['ctrl_maxdiff_vs_premask']:.1e}, mask {s['mask_ctrl_maxdiff_vs_current']:.1e}, lift {s['lift_order_maxdiff']:.1e}, "
                f"empty clusters {s['final_empty_clusters']}/{s['final_cluster_slots']} ({s['images_with_empty_cluster']} images), empty-row mass max {s['empty_row_mass_max']:.2e}, image mass min {s['image_routing_mass_min']:.3f}")
print(f"logs checked: {n} (expected {want}), failed: {bad}"); sys.exit(0 if bad == 0 and n == want else 1)
PYEOF
}
export -f grp cfg par score; export PY C K O M ENVR
rc=0
case ${1:-} in
parity)
  score PARK8 rk_score_k8parity.py flickr25k 43 mideval || rc=1
  controls "$O/PARK8/mideval/*.log" 1 8 || rc=1
  env -u PYTHONPATH $PY - <<'PYEOF' || rc=1
import json, math
a = json.load(open("stageRK/k16/out/PARK8/mideval/flickr25k_base_s43.json")); b = json.load(open("stageRK/r4repeat/out/R4/mideval/flickr25k_base_s43.json"))
num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
keys = sorted(k for k in b if num(b[k])); diff = [k for k in keys if not (num(a.get(k)) and a[k] == b[k])]
print(f"K8 parity (diagnostics copy) vs recorded R4 mideval flickr s43: {len(keys)} numeric fields, {len(diff)} differ", diff[:5])
print("  eval_mAP_at_R", a.get("eval_mAP_at_R"), b.get("eval_mAP_at_R"), "| unique", a.get("eval_unique_code_ratio"), b.get("eval_unique_code_ratio"))
raise SystemExit(0 if keys and not diff else 1)
PYEOF
  ;;
smoke)
  score R4K16 rk_score_k16.py flickr25k 43 mideval || rc=1
  controls "$O/R4K16/mideval/flickr25k_base_s43.log" 1 16 || rc=1;;
all)
  fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((4 * 1024 * 1024 + 102400)) ] || { echo "disk floor"; exit 1; }
  J=$K/jobs.txt; : > $J
  while read ds s d; do case $ds in \#*|"") continue;; esac; for k in mideval decoding near collision; do echo "$ds $s $k" >> $J; done; done < $M
  echo "jobs: $(wc -l < $J) (expected 36); start $(date '+%F %T'); load $(cut -d' ' -f1 /proc/loadavg)"
  xargs -P 10 -L 1 bash -c 'score R4K16 rk_score_k16.py "$0" "$1" "$2"' < $J || rc=1
  for k in mideval decoding near collision; do n=$(ls $O/R4K16/$k/*_s4[234].json 2>/dev/null | wc -l); echo "scored K16 $k: $n of 9"; [ $n -eq 9 ] || rc=1; done
  controls "$O/R4K16/*/*_s4[234].log" 36 16 || { echo "K16 CONTROL CHECK FAILED"; rc=1; }
  env -u PYTHONPATH $PY $K/summarize_k16.py || rc=1;;
*) echo "usage: run_k16.sh parity|smoke|all"; exit 2;;
esac
echo "run_k16 $1 rc=$rc $(date '+%F %T')"; exit "$rc"
