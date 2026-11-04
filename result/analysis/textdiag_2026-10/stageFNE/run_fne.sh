#!/usr/bin/env bash
# FNE-LEO (2026-11-03; decision_fne_leo_screen_20261103): smoke = P4 (pinned vs --fne off, Flickr 1 epoch, same GPU, sequential) + P6
# (--fne on, Flickr 1 epoch); all = the 3 fixed seed-42 cells (COCO T10W15 N44, NUS N9, Flickr N9) through stageL/run_queue_main.sh
# (run dirs moved to the main result/), then the existing scorer chain on the pre-specified final epoch (COCO e044, NUS / Flickr e009)
# through the DEFAULT path (FNE keeps the CURRENT architecture), then summarize_fne.py. Disk floor 4 GB free on /home at every stage.
#   run_fne.sh smoke "<gpuA> <gpuB>" | run_fne.sh all "<gpu> <gpu> <gpu>"     Exits with the failing status. No test, terminal or pin access.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=$TD/stageFNE
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageFNE_leo_20261103; Q=$TD/stageL/run_queue_main.sh; mkdir -p $B $O/out
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
floor() { local fk; fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $(( $1 * 1024 * 1024 )) ] || { echo "disk floor: < $1 GB free on /home ($((fk / 1024)) MB) at $2"; return 1; }; }
gpufree() { for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" && { echo "GPU $g busy"; return 1; }; done; return 0; }
tag() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10W15FNELEO_N44_s42;; nus) echo td1_nus_V6fK64apG0PSFNELEO_N9_s42;; flickr25k) echo td1_flickr_V6fK64apG0PSFNELEO_N9_s42;; esac; }
ep() { case $1 in coco) echo e044;; *) echo e009;; esac; }
grp() { case $1 in coco) echo coco_T10W15;; nus) echo nus_base;; flickr25k) echo flickr25k_base;; esac; }
rdir() { local M; mapfile -t M < <(ls -d $R/*_$1+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || return 1; echo "${M[0]}"; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
score() { local ds=$1 k=$2 n d o; n=$(grp $ds)_s42; d=$(rdir $(tag $ds)) || return 1; d=$d/epoch_ckpt/$(ep $ds); cfg $ds; o=$O/out/FNELEO/$k; mkdir -p $o
  [ -s $o/$n.json ] && return 0
  case $k in
    mideval) timeout 7200 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $PY stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $PY stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
export -f tag ep grp rdir cfg score; export PY R C O ENVR TD
rc=0
case ${1:-} in
smoke)
  read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 2 ] || { echo "give 2 GPUs"; exit 2; }
  floor 5 smoke || exit 1; gpufree "${G[@]}" || exit 1
  S=$O/smoke; SB=$B/smoke; mkdir -p $SB
  bash $Q ${G[0]} $SB 1800 $S/td1_flickr_FNEP4pinSMK1_s42.cmd $S/td1_flickr_FNEP4offSMK1_s42.cmd > $SB/queue_gpu${G[0]}.log 2>&1 & pA=$!
  bash $Q ${G[1]} $SB 1800 $S/td1_flickr_FNEP6onSMK1_s42.cmd > $SB/queue_gpu${G[1]}.log 2>&1 & pB=$!
  wait $pA || rc=1; wait $pB || rc=1
  $PY - <<'PYEOF' || rc=1
import csv, glob, json, math, sys
R = "/home/yschoi/GroundedDNA/result"
def rd(t):
    m = glob.glob(f"{R}/*_{t}+bs+64+e+60+proj_lr+0.001"); assert len(m) == 1, (t, m); return m[0]
pin, off, on = rd("td1_flickr_FNEP4pinSMK1_s42"), rd("td1_flickr_FNEP4offSMK1_s42"), rd("td1_flickr_FNEP6onSMK1_s42")
assert len({pin, off, on}) == 3
rows = lambda d: list(csv.DictReader(open(d + "/log.csv")))
a, b = rows(pin), rows(off)
ok4 = len(a) == len(b) > 0 and list(a[0]) == list(b[0]) and all(x == y for x, y in zip(a, b))
print("P4 flag-off parity (log.csv rows / columns / values identical):", ok4, len(a), "rows", len(a[0]) if a else 0, "columns")
if not ok4:
    for x, y in zip(a, b):
        for k in x:
            if x[k] != y.get(k):
                print("  differs", k, x[k], y.get(k))
import re
args = {}
for line in open(on + "/args.txt"):
    mm = re.match(r"^([A-Za-z0-9_]+)-+(.*)$", line.strip())
    if mm:
        args[mm.group(1)] = mm.group(2)
c = rows(on); last = c[-1]
fin = lambda v: v not in (None, "") and math.isfinite(float(v))
evk = [k for k in last if k.startswith("eval_")]
st = json.load(open(on + "/fne_stats.json")); en = json.load(open(on + "/fne_entry.json"))
ep = sorted(st["per_epoch"]); sh = {m: round(v["masked_share"], 4) for m, v in st["per_epoch"][ep[-1]].items()}
calls = {m: v["calls"] for m, v in st["per_epoch"][ep[-1]].items()}
chk = {"siglip_cos": args.get("hash_target_mode") == "siglip_cos", "gumbel off": args.get("use_gumbel_softmax") == "False",
       "5 slots": args.get("num_semantic_parts") == "5", "train loss finite": fin(last.get("train_loss")),
       "eval_mAP / eval_mAP_at_R finite": fin(last.get("eval_mAP")) and fin(last.get("eval_mAP_at_R")),
       "bound": en["bound"] is True, "relation sha": en["relation_sha256"] == st["relation_meta"]["npz_sha256"],
       "4 axes masked, calls equal": len(sh) == 4 and len(set(calls.values())) == 1 and min(calls.values()) > 0,
       "masked share in (0, .5)": all(0 < v < 0.5 for v in sh.values())}
print("P6 on smoke:", json.dumps(chk), "masked share", sh, "calls", calls, "all-masked anchors", {m: v["all_masked_anchors"] for m, v in st["per_epoch"][ep[-1]].items()})
sys.exit(0 if ok4 and all(chk.values()) else 1)
PYEOF
  ;;
all)
  read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }
  floor 5 launch || exit 1; gpufree "${G[@]}" || exit 1
  i=0; pids=()
  for ds in coco nus flickr25k; do bash $Q ${G[$i]} $B 10800 $O/cmds/$(tag $ds).cmd > $O/out/queue_gpu${G[$i]}.log 2>&1 & pids+=($!); i=$((i + 1)); done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  nt=0; for ds in coco nus flickr25k; do d=$(rdir $(tag $ds)) && [ -s $d/epoch_ckpt/$(ep $ds)/model_state_dict.pth ] && [ -s $d/fne_stats.json ] && nt=$((nt + 1)); done
  echo "trained: $nt of 3"; [ $nt -eq 3 ] || { echo "run_fne all rc=1 $(date '+%F %T')"; exit 1; }
  floor 4 scoring || exit 1
  J=$O/jobs_42.txt; : > $J
  for ds in coco nus flickr25k; do for k in mideval decoding near collision; do echo "$ds $k" >> $J; done; done
  xargs -P 12 -L 1 bash -c 'score "$0" "$1"' < $J || rc=1
  for k in mideval decoding near collision; do n=0; for ds in coco nus flickr25k; do [ -s $O/out/FNELEO/$k/$(grp $ds)_s42.json ] && n=$((n + 1)); done
    echo "scored $k: $n of 3"; [ $n -eq 3 ] || rc=1; done
  floor 4 summary || rc=1
  env -u PYTHONPATH $PY $O/summarize_fne.py || rc=1;;
*) echo "usage: run_fne.sh smoke \"<gpuA> <gpuB>\" | all \"<g> <g> <g>\""; exit 2;;
esac
echo "run_fne $1 rc=$rc $(date '+%F %T')"; exit "$rc"
