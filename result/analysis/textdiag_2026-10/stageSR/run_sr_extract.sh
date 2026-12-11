#!/usr/bin/env bash
# SR validation extraction launcher (follow-up audits 2026-11-25). WRITTEN FOR LATER; not run during preparation.
# Runs the manifest's 21 extractions SEQUENTIALLY on CPU (CUDA_VISIBLE_DEVICES empty, the manifest's thread count), each
# under the BIOG wrapper with the manifest's per-extraction timeout, then --compat and the V4 three-way check.
# Identity (sr_preflight.py): before anything, the manifest's real structure (21 exact arm-dataset-seed entries, no
# duplicates, no problems), every pinned shared source / SR tool / data file, this launcher and the helper themselves,
# every stored V4 reference record, absent outputs and free disk; right before EACH extraction, the pins again and that
# entry's checkpoint, args.txt, runtime sidecar and run config.pt. Stops at the FIRST failure; never retries; never
# overwrites. Usage (from tmux via tmux_run.sh): run_sr_extract.sh <extract_manifest.json>
# Exit codes: 0 all done; 2 usage / pre-check; 5 entry identity check; 10 extraction failed; 11 compat failed;
#             12 V4 failed. The exit code is the failing child's class, never the last echo's.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
HERE=$(cd "$(dirname "$0")" && pwd) || exit 2
SELF="$HERE/$(basename "$0")"
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
MAN=${1:-}
[ -n "$MAN" ] && [ -f "$MAN" ] || { echo "usage: run_sr_extract.sh <extract_manifest.json>"; exit 2; }
cd "$TD" || exit 2
echo "[sr-extract] begin $(date '+%Y-%m-%d %H:%M:%S %Z') manifest $MAN sha256 $(sha256sum "$MAN" | cut -c1-64)"
"$PY" "$HERE/sr_preflight.py" preflight "$MAN" "$SELF" || exit 2

N=$("$PY" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["entries"]))' "$MAN") || exit 2
exec 3< <("$PY" - "$MAN" <<'EOF'
import json, sys
for i, e in enumerate(json.load(open(sys.argv[1]))["entries"]):
    print("\t".join(str(x) for x in (i, e["arm"], e["dataset"], e["seed"], e["epoch_dir"], e["out_npz"],
                                     e["timeout_s"], e["threads"], repr(e["stored_mAP_at_R"]))))
EOF
)
done_n=0
while IFS=$'\t' read -r -u 3 i arm ds seed epd out tmo thr stored; do
  stem=${out%.npz}
  "$PY" "$HERE/sr_preflight.py" entry "$MAN" "$i" "$SELF" || { echo "[sr-extract] identity check failed before $arm $ds s$seed; nothing run"; exit 5; }
  mkdir -p "$(dirname "$out")"
  echo "[sr-extract] $((i+1))/$N $arm $ds s$seed run $(date '+%H:%M:%S') timeout ${tmo}s threads $thr"
  timeout --kill-after=60 "$tmo" env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" \
    CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 nice -n 10 \
    "$PY" stageRA/postbio_score.py --mode BIOG -- "$HERE/sr_codes.py" --result_dir "$epd" --out "$out" > "$stem.log" 2>&1
  rc=$?
  [ "$rc" -eq 0 ] || { echo "[sr-extract] extraction failed rc=$rc ($arm $ds s$seed); log $stem.log; no retry"; exit 10; }
  env OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" timeout 1800 "$PY" "$HERE/sr_score.py" --dataset "$ds" \
    --codes "${arm}_s${seed}=$out" --compat --expect "$stored" --out "$stem"_compat.json >> "$stem.log" 2>&1
  rc=$?
  [ "$rc" -eq 0 ] || { echo "[sr-extract] compat failed rc=$rc ($arm $ds s$seed); no retry"; exit 11; }
  "$PY" "$HERE/v4_check.py" --manifest "$MAN" --index "$i" --sidecar "$stem.json" --compat "$stem"_compat.json \
    --out "$stem"_v4.json >> "$stem.log" 2>&1
  rc=$?
  [ "$rc" -eq 0 ] || { echo "[sr-extract] V4 FAILED ($arm $ds s$seed); see ${stem}_v4.json; stop"; exit 12; }
  done_n=$((done_n+1))
  echo "[sr-extract] $((i+1))/$N $arm $ds s$seed done $(date '+%H:%M:%S') V4 pass"
done
exec 3<&-
[ "$done_n" -eq "$N" ] || { echo "[sr-extract] only $done_n of $N entries ran"; exit 2; }
echo "[sr-extract] all $N extractions done, V4 pass on all; end $(date '+%Y-%m-%d %H:%M:%S %Z')"
exit 0
