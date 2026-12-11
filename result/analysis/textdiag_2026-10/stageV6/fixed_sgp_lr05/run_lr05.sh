#!/usr/bin/env bash
# FIXED-SGP x proj_lr .0005 pilot (2026-11-05; decision_fixed_fne_th025_completed_sgp_next_20261104; PREREGISTRATION.md here). Exits with the failing status.
#   run_lr05.sh smoke <gpu>             two-epoch (0, 1; stop_after_epoch 1 is inclusive) BASE path smoke of storage_entry.py (run dir on /data; eval_every 1; args, finite, compact save, /home untouched)
#   run_lr05.sh all "<gpuA> <gpuB>"     A0 4 scorer calls + parity gate -> B1 and A1 cells -> completion checks -> 8 scorer calls -> summarize_lr05.py -> status line
#   run_lr05.sh resume "<gpuA> <gpuB>"  amendment r2 (decision_sgp_decoder_order_20261105): smoke completion check -> label-only probe -> A0 decoder diagnostic (PYTHONHASHSEED 0, 1, 6; first pass stops) -> B0 decoder hash 0 -> B1 and A1 cells -> checks -> 8 scorer calls (decoder hash 0) -> summary -> status lines
# Run dirs stay on /data/yschoi/gdna_fixedh_route/result. No test, terminal or pin access; nothing moved or deleted.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python; K=$TD/stageV6/fixed_sgp_lr05; RR=/data/yschoi/gdna_fixedh_route/result; C=/home/yschoi/gdna_cache_dense
A0D="/home/yschoi/GroundedDNA/result/261031+flickr25k_setting1_td1_flickr_V6fK64apG0PSAe15LA02KN_N9_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e009"
REPLY=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt; STATE=$TD/STATE.md
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl
TA=td1_flickr_V6fK64apG0PSAe15LA02KNLR05_N9_s42; TB=td1_flickr_V6fK64apG0PSLR05_N9_s42; TS=td1_flickr_V6fK64apG0PSLR05SMK1_s42
B0D="/home/yschoi/GroundedDNA/result/261022+flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e009"
floorm() { local fm; fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -ge "$1" ] || { echo "disk floor: $fm MiB free on /home < $1 MiB at $2"; return 1; }; }
gpufree() { for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" && { echo "GPU $g busy"; return 1; }; done; return 0; }
rdir() { local M; mapfile -t M < <(ls -d $RR/*_$1+bs+64+e+60+proj_lr+0.0005 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "rdir $1: ${#M[@]} dirs" >&2; return 1; }; echo "${M[0]}"; }
cell() { local g=$1 t=$2 tmo=$3 CMD rc; CMD=$(cat $K/cmds/$t.cmd)
  ls -d $RR/*_$t+* /home/yschoi/gdna_textdiag/result/*_$t+* /home/yschoi/GroundedDNA/result/*_$t+* >/dev/null 2>&1 && { echo "$t: a run dir already exists"; return 1; }
  ( echo "GPU=$g"; echo "CMD=$CMD"; cd /home/yschoi/gdna_textdiag; echo "HEAD=$(git rev-parse --short HEAD)"; date
    timeout --kill-after=60 "$tmo" env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$g" GDNA_NUM_SEMANTIC_PARTS=5 $PYB/${CMD}; rc=$?; echo "rc=$rc"; date; exit "$rc" ) > $K/out/$t.log 2>&1; rc=$?
  echo "$rc|$t" >> $K/out/cells.txt; echo "=== $t rc=$rc $(date '+%F %T')"; return "$rc"; }
# one decoder call with PYTHONHASHSEED on this command only; an existing output is reused only if its log starts with the same hash line, otherwise refused (never a silent stale reuse)
dec_hs() { local hs=$1 d=$2 o=$3 n=flickr25k_base_s42 r; mkdir -p "$o" "$K/out/diag"
  if [ -s "$o/$n.json" ]; then head -1 "$o/$n.log" 2>/dev/null | grep -qx "\[hash\] PYTHONHASHSEED=$hs" || { echo "refusing stale decoder output without hash $hs: $o/$n.json"; return 1; }; return 0; fi
  echo "[hash] PYTHONHASHSEED=$hs" > "$o/$n.log"
  timeout 3600 nice -n 10 env PYTHONHASHSEED=$hs $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field C_condition --slot3_field C_action --result_dir "$d" --caption_file $REF/$CAPF --out "$o/$n.json" >> "$o/$n.log" 2>&1; r=$?
  echo "$hs|$r|$d" >> "$K/out/diag/decoder_calls.txt"; return $r; }
score() { local arm=$1 k=$2 n=flickr25k_base_s42 d o; case $arm in A0) d=$A0D;; B1) d=$(rdir $TB)/epoch_ckpt/e009 || return 1;; A1) d=$(rdir $TA)/epoch_ckpt/e009 || return 1;; esac; o=$K/out/$arm/$k; mkdir -p $o
  if [ "$k" = decoding ] && [ -n "${DEC_HS:-}" ]; then dec_hs "$DEC_HS" "$d" "$o"; return $?; fi
  [ -s "$o/$n.json" ] && return 0
  case $k in
    mideval) timeout 3600 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir "$d" --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field C_condition --slot3_field C_action --result_dir "$d" --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $PY stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes v6c --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF --extra_rows_from_caption_file --result_dir "$d" --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $PY stageRA/collision_decomp.py --result_dir "$d" --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
batch() { local J=$K/jobs_$1.txt arm k n; : > $J; shift; for arm in "$@"; do for k in mideval decoding near collision; do echo "$arm $k" >> $J; done; done
  xargs -P 8 -L 1 bash -c 'score "$0" "$1"' < $J; local r=$?; n=0; for arm in "$@"; do for k in mideval decoding near collision; do [ -s $K/out/$arm/$k/flickr25k_base_s42.json ] && n=$((n + 1)); done; done
  echo "scored: $n of $(( $# * 4 ))"; [ $r -eq 0 ] && [ $n -eq $(( $# * 4 )) ]; }
export -f rdir score dec_hs; export PY RR K ENVR REF CAPF TA TB A0D TD
rc=0
case ${1:-} in
smoke)
  g=${2:-}; [ -n "$g" ] || { echo "give a GPU"; exit 2; }; gpufree $g || exit 1; floorm 4100 smoke || exit 1
  cell $g $TS 1800 || rc=1
  env -u PYTHONPATH TAG=$TS $PY - <<'PYEOF' || rc=1
import csv, glob, math, os, re
t = os.environ["TAG"]; RR = os.environ["RR"]; m = glob.glob(f"{RR}/*_{t}+bs+64+e+60+proj_lr+0.0005")
other = glob.glob(f"/home/yschoi/gdna_textdiag/result/*_{t}+*") + glob.glob(f"/home/yschoi/GroundedDNA/result/*_{t}+*")
assert len(m) == 1, m; d = m[0]; a = {}
for line in open(d + "/args.txt"):
    mm = re.match(r"^([A-Za-z0-9_]+)-+(.*)$", line.strip())
    if mm: a[mm.group(1)] = mm.group(2)
rows = list(csv.DictReader(open(d + "/log.csv"))); fin = lambda v: v not in (None, "") and math.isfinite(float(v)); last = rows[-1]
sz = os.path.getsize(d + "/model_state_dict.pth") / 1048576
chk = {"run dir on /data": d.startswith("/data/yschoi/gdna_fixedh_route/result/"), "no run dir on /home": not other, "proj_lr .0005": a.get("proj_lr") == "0.0005", "text_adapter_lr None": a.get("text_adapter_lr") == "None",
       "siglip_cos": a.get("hash_target_mode") == "siglip_cos", "gumbel off": a.get("use_gumbel_softmax") == "False", "5 slots": a.get("num_semantic_parts") == "5", "2 log rows": len(rows) == 2,
       "train finite": all(fin(v) for r in rows for k, v in r.items() if k.startswith("train_") and v not in ("", None)), "eval finite": fin(last.get("eval_mAP")) and fin(last.get("eval_mAP_at_R")),
       "compact final (< 100 MiB)": sz < 100}
print("storage smoke:", chk, f"final {sz:.0f} MiB"); raise SystemExit(0 if all(chk.values()) else 1)
PYEOF
  ;;
all)
  read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 2 ] || { echo "give 2 GPUs"; exit 2; }
  floorm 4100 launch || exit 1; gpufree "${G[@]}" || exit 1
  ( cd $K && sha256sum -c --quiet PINS.txt ) || { echo "pins broken"; rc=1; }
  if [ $rc -eq 0 ]; then batch a0 A0 || rc=1; fi
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $K/summarize_lr05.py --parity-a0 || { echo "A0 PARITY FAILED -> STOP (no training)"; rc=1; }; fi
  if [ $rc -eq 0 ]; then
    cell ${G[0]} $TB 3600 & p1=$!; cell ${G[1]} $TA 3600 & p2=$!
    wait $p1 || rc=1; wait $p2 || rc=1
    env -u PYTHONPATH $PY $K/summarize_lr05.py --check-cells || rc=1
  fi
  if [ $rc -eq 0 ]; then floorm 4100 scoring && batch new B1 A1 || rc=1; fi
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $K/summarize_lr05.py || rc=1; fi
  now=$(date '+%Y-%m-%d %H:%M KST')
  printf '\n=== %s — [status only, no scientific claim] fixed_sgp_lr05 runner finished rc=%s; summary (if rc 0): stageV6/fixed_sgp_lr05/SUMMARY_FIXED_SGP_LR05.md; log /data/yschoi/gdna_p3exec_authority/runs/lr05_cells.log ===\n' "$now" "$rc" >> $REPLY
  printf '%s\n' "- $now: fixed_sgp_lr05 runner finished rc=$rc (status only)." >> $STATE;;
resume)
  note() { local now; now=$(date '+%Y-%m-%d %H:%M KST'); printf '\n=== %s — [status only, no scientific claim] fixed_sgp_lr05 r2: %s ===\n' "$now" "$1" >> $REPLY; printf '%s\n' "- $now: fixed_sgp_lr05 r2: $1" >> $STATE; }
  read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 2 ] || { echo "give 2 GPUs"; exit 2; }
  floorm 4100 resume || exit 1; gpufree "${G[@]}" || exit 1
  ( cd $K && sha256sum -c --quiet PINS.txt ) || { echo "pins broken"; rc=1; }
  { grep -qx "0|$TS" $K/out/cells.txt && ls -d $RR/*_$TS+bs+64+e+60+proj_lr+0.0005 >/dev/null 2>&1; } || { echo "smoke completion not found"; rc=1; }
  mkdir -p $K/out/diag; pass=""
  if [ $rc -eq 0 ]; then for hs in 0 1 6; do timeout 900 env PYTHONHASHSEED=$hs $ENVR $PY $K/vocab_probe_lr05.py --result_dir "$A0D" --caption_file $REF/$CAPF --slot2 C_condition --slot3 C_action --out $K/out/diag/vocab_probe_hs$hs.json > $K/out/diag/vocab_probe_hs$hs.log 2>&1 || { echo "label probe failed: hash $hs"; rc=1; break; }; done; fi
  if [ $rc -eq 0 ]; then for hs in 0 1 6; do dec_hs $hs "$A0D" $K/out/diag/hs$hs/decoding || { echo "decoder call failed: hash $hs"; rc=1; break; }
      if env -u PYTHONPATH $PY $K/summarize_lr05.py --parity-diag $hs; then pass=$hs; break; fi; done
    if [ $rc -eq 0 ] && [ -z "$pass" ]; then rc=1; note "A0 diagnostic: no hash of 0, 1, 6 reproduced the stored decoder output -> not resolved by this check; STOP (no training); $K/out/diag"; elif [ $rc -eq 0 ]; then note "A0 diagnostic: hash $pass reproduced the stored decoder output within 1e-6 (codon + codeword, 4 axes); gate passed; final comparison stays hash 0; continuing to B0 decoder and the 2 cells"; else note "A0 diagnostic: technical failure; STOP (no training); see lr05r2_cells.log"; fi; fi
  if [ $rc -eq 0 ]; then dec_hs 0 "$B0D" $K/out/hs0/B0/decoding || { echo "B0 decoder failed"; rc=1; }; fi
  if [ $rc -eq 0 ]; then floorm 4100 cells && gpufree "${G[@]}" || rc=1; fi
  if [ $rc -eq 0 ]; then cell ${G[0]} $TB 3600 & p1=$!; cell ${G[1]} $TA 3600 & p2=$!; wait $p1 || rc=1; wait $p2 || rc=1; env -u PYTHONPATH $PY $K/summarize_lr05.py --check-cells || rc=1; fi
  if [ $rc -eq 0 ]; then export DEC_HS=0; floorm 4100 scoring && batch new B1 A1 || rc=1; fi
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $K/summarize_lr05.py || rc=1; fi
  note "runner finished rc=$rc; summary (if rc 0): stageV6/fixed_sgp_lr05/SUMMARY_FIXED_SGP_LR05.md; log /data/yschoi/gdna_p3exec_authority/runs/lr05r2_cells.log";;
resume3)
  # amendment r3 (decision_sgp_missing_order_20261105): label-only search 7..64 for the fixed restoration target -> ONE A0 decoder call with the first matching seed -> gate -> as resume. Existing hash 0, 1, 6 outputs and the smoke are reused.
  note() { local now; now=$(date '+%Y-%m-%d %H:%M KST'); printf '\n=== %s — [status only, no scientific claim] fixed_sgp_lr05 r3: %s ===\n' "$now" "$1" >> $REPLY; printf '%s\n' "- $now: fixed_sgp_lr05 r3: $1" >> $STATE; }
  END="SGP pilot ends as unfinished for an evaluation-reproducibility reason; model effect not evaluated; moving to the CURRENT selection freeze"
  read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 2 ] || { echo "give 2 GPUs"; exit 2; }
  floorm 4100 resume3 || exit 1; gpufree "${G[@]}" || exit 1
  ( cd $K && sha256sum -c --quiet PINS.txt ) || { echo "pins broken"; rc=1; }
  { grep -qx "0|$TS" $K/out/cells.txt && ls -d $RR/*_$TS+bs+64+e+60+proj_lr+0.0005 >/dev/null 2>&1; } || { echo "smoke completion not found"; rc=1; }
  [ -s $K/out/diag/restore_target.json ] && [ -s $K/out/diag/hs0/decoding/flickr25k_base_s42.json ] || { echo "target or hash-0 A0 output missing"; rc=1; }
  seed=""
  if [ $rc -eq 0 ]; then for hs in $(seq 7 64); do [ -e $K/out/diag/vocab_probe_hs$hs.json ] && { echo "refusing: probe for seed $hs already exists"; rc=1; break; }
      timeout 900 env PYTHONHASHSEED=$hs $ENVR $PY $K/vocab_probe_lr05.py --result_dir "$A0D" --caption_file $REF/$CAPF --slot2 C_condition --slot3 C_action --out $K/out/diag/vocab_probe_hs$hs.json > $K/out/diag/vocab_probe_hs$hs.log 2>&1 || { echo "label probe failed: seed $hs"; rc=1; break; }
      if env -u PYTHONPATH $PY $K/summarize_lr05.py --match-target $hs; then seed=$hs; break; fi; done; fi
  if [ $rc -eq 0 ] && [ -z "$seed" ]; then rc=1; note "no seed in 7..64 matches the restoration target; $END"; elif [ $rc -ne 0 ]; then note "label search: technical failure; $END; see lr05r3_cells.log"; fi
  if [ $rc -eq 0 ]; then echo "restoration seed: $seed"; dec_hs $seed "$A0D" $K/out/diag/hs$seed/decoding || { rc=1; note "A0 decoder call failed (seed $seed); $END"; }; fi
  if [ $rc -eq 0 ]; then if env -u PYTHONPATH $PY $K/summarize_lr05.py --parity-diag $seed; then note "A0 restoration test: seed $seed reproduced the stored decoder output within 1e-6 (codon + codeword, 4 axes); gate passed; comparison stays hash 0; continuing to B0 decoder and the 2 cells"; else rc=1; note "A0 restoration test: seed $seed did NOT reproduce the stored decoder output; $END; $K/out/diag"; fi; fi
  if [ $rc -eq 0 ]; then dec_hs 0 "$B0D" $K/out/hs0/B0/decoding || { echo "B0 decoder failed"; rc=1; }; fi
  if [ $rc -eq 0 ]; then floorm 4100 cells && gpufree "${G[@]}" || rc=1; fi
  if [ $rc -eq 0 ]; then cell ${G[0]} $TB 3600 & p1=$!; cell ${G[1]} $TA 3600 & p2=$!; wait $p1 || rc=1; wait $p2 || rc=1; env -u PYTHONPATH $PY $K/summarize_lr05.py --check-cells || rc=1; fi
  if [ $rc -eq 0 ]; then export DEC_HS=0; floorm 4100 scoring && batch new B1 A1 || rc=1; fi
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $K/summarize_lr05.py || rc=1; fi
  note "runner finished rc=$rc; summary (if rc 0): stageV6/fixed_sgp_lr05/SUMMARY_FIXED_SGP_LR05.md; log /data/yschoi/gdna_p3exec_authority/runs/lr05r3_cells.log";;
*) echo "usage: run_lr05.sh smoke <gpu> | all \"<gpuA> <gpuB>\" | resume \"<gpuA> <gpuB>\" | resume3 \"<gpuA> <gpuB>\""; exit 2;;
esac
echo "run_lr05 ${1:-} rc=$rc $(date '+%F %T')"; exit "$rc"
