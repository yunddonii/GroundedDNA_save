#!/usr/bin/env bash
# G1V16 (2026-11-27; supervision 78e8d221 section 2 / fa18c088 section 2): a COPY of tools/g1v15.sh (unchanged there) with ONE arm, vb2:
#   the pinned VB2 Flickr smoke command (stageBB/cmds, PINS_BB_VB2; reference run 2026-11-25 07:03, pre-D-b tree) with only the tag
#   changed (VB2SMK -> G1V16VB2SMK), on the CURRENT tree (= POST_APPLY), same GPU index as the reference (2), timeout 600 s; then
#   check_g1v16.py (G1V15 rules with arm vb2 + the args.txt F1 rule). Manifest G1V16_MANIFEST.json (g1v16_manifest.py). One attempt;
#   a failure is reported, never retried, and adds no VB2 cells. Scope: this one Flickr 2-epoch run.
#   Usage: g1v16.sh | G1V16_OUT=<scratch> g1v16.sh --gates-only
# ---- g1v15.sh header ----
# Stage BB D-b G1V15 (2026-11-25; DB_TEXT_CONSUMERS v3.1 section 5.4): every new text flag off, under the APPLIED D-b source.
#   arm cpd: the pinned CPD Flickr smoke command (stageV8/cmds, PINS_CPD) with only the tag changed (CPDSMK -> G1V15CPDSMK), old cache
#   arm fz : the pinned FZ  Flickr smoke command (stageBB/cmds, PINS_BB_FZ) with only the tag changed (FZSMK -> G1V15FZSMK), pfx10 cache
# Each arm runs on the SAME GPU index as its reference run (read from the reference log's GPU= line; refused if busy), sequentially, under
# a 600 s timeout, then check_g1v15.py compares it with the stored reference run (log.csv cells, config keys, model + criterion state,
# sidecar, training-log lines). NOT cleared yet: submitted with the tool package; run once only after the supervision confirms it.
# (v2, supervision 15:1x items 1 and 3) G1V15_MANIFEST.json (g1v15_manifest.py make, written once before the run) fixes the reference run
# directories, their five output files, the reference training logs, commands and pins, the tools (this script, the checker, the gates, the
# optimizer-order check and its passing result) and POST_APPLY. It is verified before anything else, after each arm's comparison and at
# the end; the comparator gets ONLY the recorded reference paths (no glob after training). A change of any recorded file or of the shared
# tree during the run exits 12 even when the comparison passed. The optimizer group / parameter order is checked by
# optimizer_order_check.py (its result must say pass true; it is in the manifest), not by the empty [optimizer] message lists.
# Usage: g1v15.sh            (real run; exits non-zero at the first failure; never retried)
#        G1V15_OUT=<scratch dir> g1v15.sh --gates-only   (every gate + command generation for both arms, read-only on the tree; stops
#        before any training; used as the static pre-verification against the real files)
set -u
MODE=${1:-run}
[ $# -le 1 ] && { [ "$MODE" = run ] || [ "$MODE" = --gates-only ]; } || { echo "usage: g1v16.sh [--gates-only]"; exit 2; }
[ "$MODE" = run ] || [ -n "${G1V16_OUT:-}" ] || { echo "--gates-only needs G1V16_OUT (a scratch directory)"; exit 2; }
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; V8=$TD/stageV8; BB=$TD/stageBB; R=/home/yschoi/GroundedDNA/result
DEV=/home/yschoi/gdna_bb_dev/db_text_suffix_20261125; TOOLS=$DEV/tools; PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python
G16=$BB/g1v16; O=${G1V16_OUT:-$BB/out/G1V16_smoke}; MAN=$G16/G1V16_MANIFEST.json; PINS=$G16/PINS_G1V16.txt
# (G1V16) the current-tree traced trainer set (PINS_BB_VTB2) + the reference pin and command + the tools, before and after the run
( cd $G16 && sha256sum -c --quiet $PINS ) || { echo "PINS_G1V16 broken: refused before training"; exit 1; }
[ -f $MAN ] || { echo "no $MAN (g1v16_manifest.py make)"; exit 1; }
$PY -I $G16/g1v16_manifest.py verify --manifest $MAN || { echo "manifest does not verify: refused before training"; exit 1; }
postcheck(){ $PY -I $G16/g1v16_manifest.py verify --manifest $MAN && ( cd /home/yschoi/gdna_textdiag && sha256sum -c --quiet $DEV/POST_APPLY_SHA256.txt ) && ( cd $G16 && sha256sum -c --quiet $PINS ); }
[ ! -e "$O" ] || { echo "$O exists; G1V16 runs once"; exit 1; }
[ -f $DEV/POST_APPLY_SHA256.txt ] || { echo "no POST_APPLY_SHA256.txt: the D-b source is not applied"; exit 1; }
( cd /home/yschoi/gdna_textdiag && sha256sum -c --quiet $DEV/POST_APPLY_SHA256.txt ) || { echo "shared tree differs from the applied D-b hashes"; exit 1; }
fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -ge 22528 ] || { echo "disk floor: /home $fm MiB"; exit 1; }
mkdir -p $O
run_arm(){   # arm reftag newtag cmddir pins allowed_not_imported   (reference dir and log: from the manifest only)
  local arm=$1 reftag=$2 tag=$3 cdir=$4 pins=$5 allowed=$6 so=$O/$1
  local refdir reflog; refdir=$($PY -I $G16/g1v16_manifest.py get --manifest $MAN --arm $arm --key ref_dir) || return 1
  reflog=$($PY -I $G16/g1v16_manifest.py get --manifest $MAN --arm $arm --key ref_log) || return 1
  local h; h=$(sha256sum $cdir/$reftag.cmd | cut -c1-64)
  grep -qx "$h  $cdir/$reftag.cmd" $pins || { echo "[$arm] reference command differs from $pins"; return 1; }
  # Reference-pin gate (the pin the reference smoke ran under): every line still verifies, except (a) the D-b files, whose current hash
  # must equal POST_APPLY_SHA256.txt, and (b) the named files that the trainer does not import (stage tools / documents). Anything else
  # changed since the reference run is a refusal, so a bit difference cannot come from an unrelated source change.
  mkdir -p $so
  $PY -I $TOOLS/refpin_gate.py "$pins" "$DEV/POST_APPLY_SHA256.txt" "$allowed" "$so/ref_pin_check.json" || { echo "[$arm] reference-pin gate failed"; return 1; }
  [ -f "$reflog" ] || { echo "[$arm] reference log missing: $reflog"; return 1; }
  local G; G=$(sed -n 's/^GPU=\([0-9][0-9]*\)$/\1/p' "$reflog" | head -1); [[ "$G" =~ ^[0-9]+$ ]] || { echo "[$arm] no GPU= line in $reflog"; return 1; }
  local u; u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $G) || { echo "[$arm] nvidia-smi failed"; return 1; }
  local apps; apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "[$arm] nvidia-smi failed"; return 1; }
  printf '%s\n' "$apps" | grep -q "$u" && { echo "[$arm] GPU $G busy"; return 1; }
  [ "$(ls -d $R/*_$tag+* /home/yschoi/gdna_textdiag/result/*_$tag+* 2>/dev/null | wc -l)" -eq 0 ] || { echo "[$arm] a $tag run dir already exists"; return 1; }
  mkdir -p $so/cmds
  $PY -I - "$cdir/$reftag.cmd" "$so/cmds/$tag.cmd" "$reftag" "$tag" <<'EOF' || return 1
import os, shlex, sys
src, dst, rt, nt = sys.argv[1:]
tok = shlex.split(open(src).read().strip()); i = tok.index("--tag"); assert tok[i + 1] == rt
new = list(tok); new[i + 1] = nt
c = " ".join(shlex.quote(x) if x != "--" else x for x in new) + "\n"
assert not os.path.exists(dst), f"{dst} exists"
open(dst, "w").write(c)
got = shlex.split(open(dst).read()); diff = [k for k, (a, b) in enumerate(zip(got, tok)) if a != b]
assert len(got) == len(tok) and diff == [i + 1], (diff, len(got), len(tok))
assert not any(t.startswith("--clip_text_suffix") or t.startswith("--train_clip_text_blocks") for t in got), "a D-b flag in the command"
print(f"[G1V16] command: 1 replaced token ({rt} -> {nt}), {len(tok)} tokens")
EOF
  [ "$MODE" = --gates-only ] && { echo "[$arm] gates only: all gates passed (GPU $G free), command written; stop before training"; return 0; }
  local CMD; CMD=$(cat $so/cmds/$tag.cmd)
  echo "start $(date +%s)" > $so/times.txt
  ( echo "GPU=$G"; echo "CMD=$CMD"; cd /home/yschoi/gdna_textdiag; echo "HEAD=$(git rev-parse --short HEAD)"; date
    timeout --kill-after=60 600 env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$G" GDNA_NUM_SEMANTIC_PARTS=5 $PYB/python ${CMD#python }; rc=$?
    echo "rc=$rc"; date; exit "$rc" ) > $so/$tag.log 2>&1; local rc=$?
  echo "end $(date +%s)" >> $so/times.txt; echo "[$arm] cell rc=$rc"
  [ $rc -eq 0 ] || return 10
  local M; mapfile -t M < <(ls -d $R/*_$tag+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "[$arm] run dir count ${#M[@]}"; return 11; }
  $PY -I $G16/check_g1v16.py --new "${M[0]}" --ref "$refdir" --new_log $so/$tag.log --ref_log "$reflog" --out $so/g1v16_ok.json
  local c=$?; echo "[$arm] G1V16 check rc=$c"
  postcheck || { echo "[$arm] a recorded reference / tool / shared-tree file changed during the run: not a success"; return 12; }
  return $c
}
# named files changed since the reference runs that the trainer does not import: stageV8 stage tools (WK3 registration 2026-11-25;
# storage_entry_r7.py execs train_siglip2.py, no trainer-side file imports them) and the D-b consumer document.
# the one named file changed since the VB2 reference that the trainer does not import: the D-b consumer document (amended 11-25).
run_arm vb2 td1_flickr_V6fK64apG0PSVB2SMK_s42 td1_flickr_V6fK64apG0PSG1V16VB2SMK_s42 $BB/cmds $BB/PINS_BB_VB2.txt \
  "$BB/DB_TEXT_CONSUMERS.md" || exit $?
postcheck || { echo "final manifest / shared-tree check failed"; exit 12; }
[ "$MODE" = --gates-only ] && { echo "G1V16 gates passed (no training)"; exit 0; }
echo "G1V16 vb2 passed"; exit 0
