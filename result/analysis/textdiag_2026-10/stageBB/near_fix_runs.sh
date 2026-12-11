#!/usr/bin/env bash
# Stage BB near recovery (2026-11-25; supervision 07:1x "BB smoke near 실패 감사"). The FZ / VB2 smokes trained (rc 0) and four scorers
# passed; near stopped because a3_v2.py opened visual_tokens.f16.npy (absent from a layer-10 prefix cache) although no extra row was used.
# a3_v2.py is fixed (near_fix_20261125/a3_v2_lazy_cache_20261125.diff). Runs ONLY after the supervision's narrow confirmation.
#   near_fix_runs.sh rescore ARM   (ARM = FZ | VB2; one attempt each, attempt name near_rescore_attempt2_20261125)
#     1. pins: PINS_BB_NEARFIX_20261125.txt (fixed a3_v2 + its call path, near scorer, check_bb, this runner, the smoke checkpoints / args /
#        runtime sidecars, the prefix-cache files near reads, the ORIGINAL smoke artifacts); the original smoke must show training rc 0,
#        job_rc = four 0 + near 1, no smoke_ok.json.
#     2. composes out_rescore_near_20261125/<ARM>_smoke from byte copies of the original cells / times / jobs / job_rc / training log and the
#        four successful scorer outputs (COPIED_FROM_ORIGINAL_SHA256.txt, re-verified); out/<ARM>_smoke is never written.
#     3. near once, the same command as run_bb.sh score_dir near (OMP 4, nice 10, timeout 3600, --axes v6c --boot 200 --oracle_mix 0.0 1.0,
#        prefix-cache captions + reference text cache, no extra rows), on the original smoke checkpoint.
#     4. check_bb.py --check-smoke with BB_OUT_ROOT = out_rescore_near_20261125 (the unchanged check; its smoke_ok.json is written there).
#     5. RECOVERY_MANIFEST.json binds: original artifacts (path + sha), copies, the fixed a3_v2 sha, pins sha, new near outputs (sha), the rc
#        of near and of the check. The original status rc 1 / job_rc / failed near logs stay as they are.
#   near_fix_runs.sh equiv         OPTIONAL extra evidence, only if separately confirmed: the fixed near scorer on CPD Flickr smoke (old cache,
#                                  WITH extra rows) and CPD NUS e009 (old cache, no extra rows) vs the stored stageV8 outputs.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; O=$TD/stageBB; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
A3_FIXED=4cc79e60dd3ee00f1f81b9fba6ef7b453a5a7d9efeb674a6a67e333fb0ac783f   # a3_v2.py with the lazy-load fix (applied 2026-11-25 07:13:32)
ATTEMPT=near_rescore_attempt2_20261125
[ "$(sha256sum $TD/a3_v2.py | cut -c1-64)" = "$A3_FIXED" ] || { echo "a3_v2.py is not the fixed version ($A3_FIXED)"; exit 3; }
( cd $O && sha256sum -c --quiet PINS_BB_NEARFIX_20261125.txt ) || { echo "recovery pins broken"; exit 3; }
rdir() { local M; mapfile -t M < <(ls -d $R/*_$1+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "rdir $1: ${#M[@]}" >&2; return 1; }; echo "${M[0]}"; }
near() {  # near <ckpt dir> <ref cache> <axes> <capf> <extra flag or ''> <out dir> <name>   (= run_bb.sh score_dir near)
  local d=$1 ref=$2 ax=$3 capf=$4 ex=$5 o=$6 n=$7; mkdir -p $o/gstrat
  [ -s $o/$n.json ] && { echo "refusing to reuse $o/$n.json"; return 1; }
  timeout 3600 nice -n 10 $ENVR $PY stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $ax --boot 200 --oracle_mix 0.0 1.0 \
    --caption_file $ref/$capf --reference_text_cache $ref $ex --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1; }
MODE=${1:-}
case $MODE in
rescore)
  ARM=${2:-}; [[ "$ARM" =~ ^(FZ|VB2)$ ]] || { echo "rescore FZ|VB2"; exit 2; }
  SO=$O/out/${ARM}_smoke; NR=$O/out_rescore_near_20261125; DST=$NR/${ARM}_smoke; tag=td1_flickr_V6fK64apG0PS${ARM}SMK_s42
  [ ! -e $DST ] || { echo "$DST exists; the recovery runs once"; exit 4; }
  [ "$(cat $SO/cells.txt)" = "0|$tag" ] || { echo "original training cell is not rc 0"; exit 7; }
  [ "$(sort $SO/job_rc.txt | cut -d' ' -f1 | tr '\n' ' ')" = "0|collision 0|decoding 0|mideval 0|usage 1|near " ] || { echo "unexpected original job_rc"; cat $SO/job_rc.txt; exit 7; }
  [ ! -e $SO/smoke_ok.json ] || { echo "the original smoke already has smoke_ok.json"; exit 7; }
  d=$(rdir $tag) || exit 5
  mkdir -p $DST/$ARM || exit 8
  for f in cells.txt times.txt $tag.log job_rc.txt jobs.txt; do cp -p $SO/$f $DST/$f; done
  for k in mideval decoding collision usage; do cp -a $SO/$ARM/$k $DST/$ARM/$k; done
  ( cd $SO && find cells.txt times.txt $tag.log job_rc.txt jobs.txt $ARM/mideval $ARM/decoding $ARM/collision $ARM/usage -type f | sort | xargs sha256sum ) > $DST/COPIED_FROM_ORIGINAL_SHA256.txt
  ( cd $DST && sha256sum -c --quiet COPIED_FROM_ORIGINAL_SHA256.txt ) || { echo "copy differs"; exit 9; }
  t0=$(date +%s); near $d $C/flickr25k_clip_tokens_s1_v6f_pfx10 v6c captions_axes_v6r1.jsonl "" $DST/$ARM/near flickr25k_base_s42; rn=$?; t1=$(date +%s)
  echo "$rn|near $(date +%T) ($ATTEMPT, fixed a3_v2 ${A3_FIXED:0:16}, $((t1 - t0)) s)" > $DST/job_rc_$ATTEMPT.txt; echo "near ($ATTEMPT) rc=$rn $((t1 - t0)) s"
  rc_chk=99
  if [ $rn -eq 0 ]; then
    env -u PYTHONPATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= BB_OUT_ROOT=$NR $PY $O/check_bb.py --check-smoke $ARM > $DST/check_smoke_$ATTEMPT.log 2>&1; rc_chk=$?
    cat $DST/check_smoke_$ATTEMPT.log; echo "check-smoke ($ATTEMPT) rc=$rc_chk"
  fi
  $PY -I - "$SO" "$DST" "$ARM" "$tag" "$d" "$A3_FIXED" "$rn" "$rc_chk" "$O/PINS_BB_NEARFIX_20261125.txt" "$ATTEMPT" "$((t1 - t0))" <<'EOF'
import hashlib, json, os, sys
so, dst, arm, tag, d, a3, rn, rc_chk, pins, attempt, secs = sys.argv[1:]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
orig = {os.path.relpath(os.path.join(r, f), so): sha(os.path.join(r, f)) for r, _, fs in os.walk(so) for f in fs}
new = {os.path.relpath(os.path.join(r, f), dst): sha(os.path.join(r, f)) for r, _, fs in os.walk(os.path.join(dst, arm, "near")) for f in fs}
man = {"attempt": attempt, "arm": arm, "original_smoke_dir": so, "original_smoke_files_sha256": orig,
       "original_status": "run_bb smoke rc 1 (near rc 1; check-smoke not run) -- unchanged", "run_dir": d,
       "checkpoint_sha256": sha(os.path.join(d, "model_state_dict.pth")), "args_sha256": sha(os.path.join(d, "args.txt")),
       "runtime_sidecar_sha256": sha(os.path.join(d, "model_state_dict.pth.runtime.json")),
       "copies_verified": "COPIED_FROM_ORIGINAL_SHA256.txt", "fixed_a3_v2_sha256": a3, "recovery_pins": pins, "recovery_pins_sha256": sha(pins),
       "near_rc": int(rn), "near_seconds": int(secs), "near_outputs_sha256": new, "check_smoke_rc": int(rc_chk),
       "check_smoke_output": "smoke_ok.json in this directory if check_smoke_rc == 0 (written by the unchanged check_bb.py)"}
json.dump(man, open(os.path.join(dst, "RECOVERY_MANIFEST.json"), "w"), indent=1)
print("RECOVERY_MANIFEST.json written")
EOF
  rc_man=$?; echo "RECOVERY_MANIFEST writer rc=$rc_man"      # (supervision 07:30) a failed / missing manifest must fail the recovery
  [ $rn -eq 0 ] && [ $rc_chk -eq 0 ] && [ $rc_man -eq 0 ] && [ -s $DST/RECOVERY_MANIFEST.json ]; rc=$?; echo "near_fix rescore $ARM rc=$rc"; exit $rc;;
equiv)
  E=$O/out/near_fix_20261125/equiv; [ ! -e $E ] || { echo "$E exists"; exit 4; }; mkdir -p $E; rc=0
  same_json() { $PY -I -c "import json,sys; a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2])); [x.pop('module_provenance', None) for x in (a, b)]; sys.exit(0 if a == b else 1)" "$1" "$2"; }
  d1=$(rdir td1_flickr_V6fK64apG0PSCPDSMK_s42) || exit 5; S1=$TD/stageV8/out/CPD_smoke/CPD/near
  near $d1 $C/flickr25k_clip_tokens_s1_v6f v6c captions_axes_v6r1.jsonl --extra_rows_from_caption_file $E/E1 flickr25k_base_s42 || rc=1
  cmp -s $E/E1/flickr25k_base_s42.json $S1/flickr25k_base_s42.json && echo "E1 distance JSON byte-equal" || { echo "E1 distance JSON DIFFERS"; rc=1; }
  same_json $E/E1/gstrat/flickr25k_base_s42.json $S1/gstrat/flickr25k_base_s42.json && echo "E1 gstrat equal (module_provenance excepted)" || { echo "E1 gstrat DIFFERS"; rc=1; }
  d2=$(rdir td1_nus_V6fK64apG0PSCPD_N9_s42)/epoch_ckpt/e009; S2=$TD/stageV8/out/CPD/near
  near $d2 $C/nuswide_clip_tokens_s1_v6f v6c captions_axes_v6r1.jsonl "" $E/E2 nus_base_s42 || rc=1
  cmp -s $E/E2/nus_base_s42.json $S2/nus_base_s42.json && echo "E2 distance JSON byte-equal" || { echo "E2 distance JSON DIFFERS"; rc=1; }
  same_json $E/E2/gstrat/nus_base_s42.json $S2/gstrat/nus_base_s42.json && echo "E2 gstrat equal (module_provenance excepted)" || { echo "E2 gstrat DIFFERS"; rc=1; }
  echo "near_fix equiv rc=$rc"; exit $rc;;
*) echo "usage: near_fix_runs.sh rescore FZ|VB2 | equiv"; exit 2;;
esac
