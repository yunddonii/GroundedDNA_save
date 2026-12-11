#!/usr/bin/env bash
# Stage BB G1V14 (2026-11-25; plan_backbone_adaptation_20261125.md v2.1 section 5.1): every new BB flag off, old (non-prefix) cache.
# Runs the pinned CPD Flickr smoke command (stageV8/cmds, PINS_CPD) with ONLY the tag changed (CPDSMK -> G1V14SMK) under the applied BB
# source, in the same environment as stageV8/run_step.sh cell() (GPU 0 like the CPD smoke), then check_g1v14.py against the stored CPD
# smoke run (log.csv cells, config keys, checkpoint tensors, runtime sidecar). One run, no retry.   Usage: g1v14.sh GPU
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; O=$TD/stageBB; V8=$TD/stageV8; R=/home/yschoi/GroundedDNA/result
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python
G=${1:-}; [[ "$G" =~ ^[0-9]+$ ]] || { echo "usage: g1v14.sh GPU"; exit 2; }
REFTAG=td1_flickr_V6fK64apG0PSCPDSMK_s42; TAG=td1_flickr_V6fK64apG0PSG1V14SMK_s42; SO=$O/out/G1V14_smoke
[ ! -e $SO ] || { echo "$SO exists; G1V14 runs once"; exit 1; }
h=$(sha256sum $V8/cmds/$REFTAG.cmd | cut -c1-64)
grep -qx "$h  $V8/cmds/$REFTAG.cmd" $V8/PINS_CPD.txt || { echo "CPD smoke command differs from PINS_CPD"; exit 1; }
( cd /home/yschoi/gdna_textdiag && sha256sum -c --quiet /home/yschoi/gdna_bb_dev/POST_APPLY_SHA256.txt ) || { echo "BB source differs from the applied hashes"; exit 1; }
$PY -I - "$V8/cmds/$REFTAG.cmd" "$O/cmds/$TAG.cmd" "$REFTAG" "$TAG" <<'EOF' || exit 1
import os, shlex, sys
src, dst, rt, nt = sys.argv[1:]
tok = shlex.split(open(src).read().strip()); i = tok.index("--tag"); assert tok[i + 1] == rt
new = list(tok); new[i + 1] = nt
c = " ".join(shlex.quote(x) if x != "--" else x for x in new) + "\n"
assert not os.path.exists(dst) or open(dst).read() == c, f"{dst} exists with different content"
open(dst, "w").write(c)
got = shlex.split(open(dst).read()); diff = [k for k, (a, b) in enumerate(zip(got, tok)) if a != b]
assert len(got) == len(tok) and diff == [i + 1], (diff, len(got), len(tok))
print(f"G1V14 command: 1 replaced token ({rt} -> {nt}), {len(tok)} tokens")
EOF
[ "$(ls -d $R/*_$TAG+* /home/yschoi/gdna_textdiag/result/*_$TAG+* 2>/dev/null | wc -l)" -eq 0 ] || { echo "a $TAG run dir already exists"; exit 1; }
u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $G) || exit 1
nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" && { echo "GPU $G busy"; exit 1; }
fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -ge 22528 ] || { echo "disk floor: /home $fm MiB"; exit 1; }
mkdir -p $SO; CMD=$(cat $O/cmds/$TAG.cmd)
echo "start $(date +%s)" > $SO/times.txt
( echo "GPU=$G"; echo "CMD=$CMD"; cd /home/yschoi/gdna_textdiag; echo "HEAD=$(git rev-parse --short HEAD)"; date
  timeout --kill-after=60 600 env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$G" GDNA_NUM_SEMANTIC_PARTS=5 $PYB/python ${CMD#python }; rc=$?
  echo "rc=$rc"; date; exit "$rc" ) > $SO/$TAG.log 2>&1; rc=$?
echo "end $(date +%s)" >> $SO/times.txt; echo "cell rc=$rc"
[ $rc -eq 0 ] || exit 10
mapfile -t M < <(ls -d $R/*_$TAG+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "run dir count ${#M[@]}"; exit 11; }
mapfile -t F < <(ls -d $R/*_$REFTAG+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#F[@]} -eq 1 ] || { echo "reference dir count ${#F[@]}"; exit 11; }
$PY -I $O/check_g1v14.py --new "${M[0]}" --ref "${F[0]}" --out $SO/g1v14_ok.json; rc=$?
echo "G1V14 check rc=$rc"; exit $rc
