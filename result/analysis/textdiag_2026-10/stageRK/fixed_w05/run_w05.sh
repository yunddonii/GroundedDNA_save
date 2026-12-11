#!/usr/bin/env bash
# FIXED-K16 x existing W .05 (COCO; 2026-11-04; decision_fixed_k16_existing_w_20261104; PREREGISTRATION.md here). CPU only, at most 24 scorer calls:
# the 3 existing W .05 COCO parents (manifest.txt) x {R0, R4K16} x {mideval, decoding, near, collision}. The scorer wrapper is the pinned
# ../k16/rk_score_k16.py (b29e0200) used as is; the scorer commands are those of ../k16/run_k16.sh (paths / labels only differ).
#   run_w05.sh all   R0 x 12 -> R0 controls + parity vs the stored W05 readouts (STOP on mismatch) -> R4K16 x 12 -> controls -> summarize_w05.py
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; C=/home/yschoi/gdna_cache_dense; K=$TD/stageRK/fixed_w05; O=$K/out; M=$K/manifest.txt
RK=$TD/stageRK/k16/rk_score_k16.py
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object
par() { awk -v s=$1 '$1=="coco" && $2==s {print $3}' $M; }
score() { local mode=$1 s=$2 k=$3 n d o W; n=coco_base_s$s; d=$(par $s); [ -n "$d" ] && [ -s $d/model_state_dict.pth ] || { echo "no parent s$s"; return 1; }
  case $mode in R0) o=$O/R0/$k;; R4) o=$O/R4K16/$k;; esac; mkdir -p $o; [ -s $o/$n.json ] && return 0
  W="$PY $RK --mode $mode --"
  case $k in
    mideval) timeout 3600 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $W stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $W stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
controls() {  # $1 = glob of logs, $2 = expected count, $3 = mode
env -u PYTHONPATH $PY - "$1" "$2" "$3" <<'PYEOF'
import glob, json, math, re, sys
pat, want, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]; bad = 0; n = 0
for f in sorted(glob.glob(pat)):
    m = re.findall(r'^\[rk\] (\{.*\})$', open(f).read(), re.M); n += 1
    if not m: print("no [rk] line:", f); bad += 1; continue
    s = json.loads(m[-1]); fin = lambda k: s.get(k) is not None and math.isfinite(float(s[k]))
    if mode == "R0":
        ok = s.get("mode") == "R0" and s.get("patched_calls") == 0
    else:
        ok = s.get("mode") == "R4" and s.get("K") == 16 and s.get("patched_calls", 0) > 0 and s.get("finite_checks", 0) > 0
        ok &= fin("ctrl_maxdiff_vs_premask") and float(s["ctrl_maxdiff_vs_premask"]) <= 1e-5
        ok &= fin("mask_ctrl_maxdiff_vs_current") and float(s["mask_ctrl_maxdiff_vs_current"]) <= 1e-6 and fin("lift_order_maxdiff") and float(s["lift_order_maxdiff"]) <= 1e-6
        ok &= fin("image_routing_mass_min") and float(s["image_routing_mass_min"]) > 0 and fin("empty_row_mass_max")
    if not ok: print("control failed:", f, s); bad += 1
    else: print(f"ok {f.split('/out/')[-1]}: mode {s['mode']}, patched {s['patched_calls']}" + ("" if mode == "R0" else
                f", ctrl {s['ctrl_maxdiff_vs_premask']:.1e}, mask {s['mask_ctrl_maxdiff_vs_current']:.1e}, lift {s['lift_order_maxdiff']:.1e}, empty clusters {s['final_empty_clusters']}/{s['final_cluster_slots']}, image mass min {s['image_routing_mass_min']:.3f}"))
print(f"logs checked: {n} (expected {want}), failed: {bad}"); sys.exit(0 if bad == 0 and n == want else 1)
PYEOF
}
export -f par score; export PY C K O M RK ENVR REF CAPF AXES FIELD
rc=0
case ${1:-} in
all)
  fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((4 * 1024 * 1024)) ] || { echo "disk floor"; exit 1; }
  for mode in R0 R4; do
    J=$K/jobs_$mode.txt; : > $J; for s in 42 43 44; do for k in mideval decoding near collision; do echo "$mode $s $k" >> $J; done; done
    echo "[$mode] jobs: $(wc -l < $J) (expected 12); start $(date '+%F %T'); load $(cut -d' ' -f1 /proc/loadavg)"
    xargs -P 10 -L 1 bash -c 'score "$0" "$1" "$2"' < $J || rc=1
    d=$([ $mode = R0 ] && echo R0 || echo R4K16)
    for k in mideval decoding near collision; do n=$(ls $O/$d/$k/coco_base_s4[234].json 2>/dev/null | wc -l); echo "[$mode] scored $k: $n of 3"; [ $n -eq 3 ] || rc=1; done
    controls "$O/$d/*/coco_base_s4[234].log" 12 $mode || { echo "[$mode] CONTROL CHECK FAILED"; rc=1; }
    if [ $mode = R0 ]; then
      [ $rc -eq 0 ] || { echo "R0 stage failed -> STOP before R4K16"; break; }
      env -u PYTHONPATH $PY $K/summarize_w05.py --parity || { echo "R0 PARITY FAILED -> STOP (no R4K16 calls)"; rc=1; break; }
    fi
  done
  [ $rc -eq 0 ] && { env -u PYTHONPATH $PY $K/summarize_w05.py || rc=1; };;
*) echo "usage: run_w05.sh all"; exit 2;;
esac
echo "run_w05 ${1:-} rc=$rc $(date '+%F %T')"; exit "$rc"
