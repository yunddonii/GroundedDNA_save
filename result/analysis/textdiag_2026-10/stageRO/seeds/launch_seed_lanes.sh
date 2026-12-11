#!/usr/bin/env bash
# (2026-12-03, stageRO seed expansion) PREPARED launcher of the 6 CPD + RO seed cells (s43 / s44 x coco / nus / flickr). NOT run until the
# release. One invocation = the one attempt; no retry. It only starts lanes; each lane is run_ro_seed_lane.sh (the s42 lane runner with
# the command / lane / manifest paths changed) under the local tmux wrapper with an outer timeout.
#   launch_seed_lanes.sh GPU_LIST [--dry-run]       GPU_LIST = comma-separated physical GPU ids chosen at release, e.g. 2,3,4,5
# Refuses (nothing started) when: the applied shared-tree shas differ (config / model / train 9d1600ba / ff5c9613 / b7122519); the
# SEED_EXEC_MANIFEST check is not OK; a seed lane status, tmux record or tmux session already exists; an arm run directory already exists;
# a listed GPU is duplicated, unknown, or NOT idle. Idle = no compute process on it (nvidia-smi --query-compute-apps), memory.used <= 100
# MiB, and no live kernel GPU lease on its UUID (lslocks on /tmp/groundeddna-d6-gpu-leases-<uid>/<uuid>.lock; read only, never taken).
# Lane plan (deterministic, from the s42 MEASURED cell times, lanes/*.status): k = min(#GPUs, 6) lanes; cells sorted by measured time
# (nus 3421 s, coco 3269 s, flickr 1702 s; then tag) and each put on the lane with the smallest measured load (ties: lowest lane).
# Per-cell timeouts = the s42 RO timeouts (coco / nus 9000 s, flickr 4500 s = 2.6-2.8 x measured); lane outer timeout = sum + 500 s (s42 rule).
# Exit: 0 started (or dry run ok); 2 usage; 3 tree / manifest; 4 existing records / runs (incl. a stored launch plan); 5 GPU not idle or
# the GPU / lease query failed (nvidia-smi or lslocks nonzero: nothing started); 6 the launch plan could not be stored or a wrapper
# failed to start.
# (f6 corrections 2 / 3, 2026-12-03) Before the first lane starts (not in --dry-run) the plan is stored once, exclusively, as
# SEED_LAUNCH_PLAN.json (lanes: GPU, name seedlane<i>, session ro_seed_l<i>, outer timeout, cells; exec / cmd manifest shas); the
# shared completion check seeds/seed_completion.py reads it before scoring. An lslocks failure is no longer read as 'no lease': exit 5.
# ROSEED_STATE_DIR (tests only; default this directory) moves the stored plan and the tmux records; lanes/ is always the lane runner's.
set -u
SD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/seeds
WRAP=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
NVSMI=${ROSEED_NVSMI:-nvidia-smi}; LSLOCKS=${ROSEED_LSLOCKS:-lslocks}; RESULT=${ROSEED_RESULT:-/home/yschoi/GroundedDNA/result}
STATE=${ROSEED_STATE_DIR:-$SD}; TM=$STATE/tmux; PLANF=$STATE/SEED_LAUNCH_PLAN.json
GPUS=${1:-}; MODE=${2:-}
[ -n "$GPUS" ] && { [ -z "$MODE" ] || [ "$MODE" = "--dry-run" ]; } || { echo "usage: launch_seed_lanes.sh GPU_LIST [--dry-run]"; exit 2; }
[[ "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "bad GPU list $GPUS"; exit 2; }
SRC=$(cd /home/yschoi/gdna_textdiag && timeout 120 sha256sum config.py model_siglip2.py train_siglip2.py | awk '{print $1}' | tr '\n' ' ')
[ "$SRC" = "9d1600ba7b54aa6cb97883eb65f9187cbdf0c2b6215b966d9e4fb1f0ef76b3c4 ff5c96138c479e69dac25ea14761f562ab6d4405c1ab0c386c4da5e03fe4198f b712251934f3f971569d1820e925613f36b906867cc3443826779358b23f968c " ] \
  || { echo "[seed-launch] applied shared-tree shas differ: $SRC"; exit 3; }
M=$(timeout 300 "$PY" -I "$SD/../verify_ro_manifest.py" "$SD/SEED_EXEC_MANIFEST.json") || true
[[ $M == OK* ]] || { echo "[seed-launch] SEED_EXEC_MANIFEST check: $M"; exit 3; }
ls "$SD"/lanes/*.status >/dev/null 2>&1 && { echo "[seed-launch] seed lane status files exist"; exit 4; }
ls "$TM"/ro_seed_l* >/dev/null 2>&1 && { echo "[seed-launch] seed tmux records exist"; exit 4; }
[ -e "$PLANF" ] && { echo "[seed-launch] a stored launch plan exists: $PLANF"; exit 4; }
tmux ls 2>/dev/null | grep -q '^ro_seed_l' && { echo "[seed-launch] a ro_seed_l* tmux session exists"; exit 4; }
for x in "$RESULT"/*CPDXBRO_N59_s43+* "$RESULT"/*CPDXBRO_N59_s44+*; do [ -e "$x" ] && { echo "[seed-launch] an arm run directory exists: $x"; exit 4; }; done
# GPU idleness (read only)
GQ=$(timeout 60 $NVSMI --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits) || { echo "[seed-launch] nvidia-smi failed"; exit 5; }
AQ=$(timeout 60 $NVSMI --query-compute-apps=gpu_uuid,pid --format=csv,noheader) || { echo "[seed-launch] nvidia-smi apps query failed"; exit 5; }
LQ=$(timeout 60 $LSLOCKS -n -o PATH 2>/dev/null) || { echo "[seed-launch] lslocks failed (rc $?): GPU leases cannot be read; nothing started"; exit 5; }
PLAN=$(timeout 120 "$PY" -I - "$GPUS" "$GQ" "$AQ" "$LQ" "$(id -u)" <<'EOF'
import sys
gpus, gq, aq, lq, uid = sys.argv[1].split(","), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
info = {}
for ln in gq.strip().splitlines():
    i, u, mem = [x.strip() for x in ln.split(",")]
    info[i] = (u, int(float(mem)))
apps = {ln.split(",")[0].strip() for ln in aq.strip().splitlines() if ln.strip()}
locks = {ln.strip() for ln in lq.splitlines() if ln.strip()}
if len(set(gpus)) != len(gpus):
    print("ERR duplicated GPU id"); sys.exit(0)
for g in gpus:
    if g not in info:
        print(f"ERR unknown GPU {g}"); sys.exit(0)
    u, mem = info[g]
    lease = f"/tmp/groundeddna-d6-gpu-leases-{uid}/{u}.lock"
    if u in apps or mem > 100 or lease in locks:
        print(f"ERR GPU {g} not idle (compute process {u in apps}, memory {mem} MiB, live lease {lease in locks})"); sys.exit(0)
R = {"coco": "V6c1fK64apG0PSLT10W15", "nus": "V6fK64apG0PS", "flickr": "V6fK64apG0PS"}
MEAS = {"coco": 3269, "nus": 3421, "flickr": 1702}        # s42 CPDXBRO measured cell seconds (lanes/lane5, lane1 .status)
TMO = {"coco": 9000, "nus": 9000, "flickr": 4500}         # s42 RO cell timeouts
cells = sorted(((MEAS[d], f"td1_{d}_{R[d]}CPDXBRO_N59_s{s}", TMO[d]) for d in R for s in (43, 44)), key=lambda c: (-c[0], c[1]))
k = min(len(gpus), len(cells))
lanes = [[] for _ in range(k)]
for c in cells:
    j = min(range(k), key=lambda i: (sum(x[0] for x in lanes[i]), i))
    lanes[j].append(c)
for i, ln in enumerate(lanes):
    print(f"LANE {i} {gpus[i]} {sum(x[2] for x in ln) + 500} " + " ".join(f"{t}:{tmo}" for _, t, tmo in ln))
EOF
) || { echo "[seed-launch] plan failed"; exit 5; }
echo "$PLAN" | grep -q '^ERR' && { echo "[seed-launch] $(echo "$PLAN" | grep '^ERR')"; exit 5; }
echo "[seed-launch] $(date '+%F %T %Z') GPUs $GPUS idle; plan:"; echo "$PLAN"
mkdir -p "$TM" || exit 6
if [ "$MODE" != "--dry-run" ]; then   # store the plan once (exclusive) before the first lane starts; failure -> exit 6, nothing started
  PSHA=$(timeout 120 "$PY" -I - "$PLANF" "$GPUS" "$PLAN" "$SD" "$(date '+%F %T %Z')" <<'EOF'
import hashlib, json, os, sys
out, gpus, plan, sd, when = sys.argv[1:6]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
lanes = []
for ln in plan.splitlines():
    if ln.startswith("LANE "):
        f = ln.split()
        i = int(f[1])
        lanes.append({"lane": i, "gpu": f[2], "name": f"seedlane{i}", "session": f"ro_seed_l{i}", "outer_timeout_s": int(f[3]),
                      "cells": [{"tag": c.rsplit(":", 1)[0], "timeout_s": int(c.rsplit(":", 1)[1])} for c in f[4:]]})
em, cm = os.path.join(sd, "SEED_EXEC_MANIFEST.json"), os.path.join(sd, "cmdgen_seeds_20261203", "RO_SEED_CMD_MANIFEST.json")
rec = {"schema": "ro_seed_launch_plan/1", "written": when, "gpus": gpus.split(","), "k": len(lanes),
       "launcher": [os.path.join(sd, "launch_seed_lanes.sh"), sha(os.path.join(sd, "launch_seed_lanes.sh"))],
       "lane_runner": [os.path.join(sd, "run_ro_seed_lane.sh"), sha(os.path.join(sd, "run_ro_seed_lane.sh"))],
       "exec_manifest": [em, sha(em), len(json.load(open(em))["files"])], "cmd_manifest": [cm, sha(cm)], "lanes": lanes}
with open(out, "x") as f:
    json.dump(rec, f, indent=1)
print(sha(out))
EOF
  ) || { echo "[seed-launch] the launch plan could not be stored ($PLANF); nothing started"; exit 6; }
  echo "[seed-launch] launch plan stored: $PLANF sha256 $PSHA"
fi
while read -r _ i g outer cells; do
  # shellcheck disable=SC2086
  if [ "$MODE" = "--dry-run" ]; then
    echo "DRY: GDNA_TMUX_STATE_DIR=$TM bash $WRAP ro_seed_l$i timeout --kill-after=120 $outer bash $SD/run_ro_seed_lane.sh $g seedlane$i $cells"
  else
    GDNA_TMUX_STATE_DIR="$TM" bash "$WRAP" "ro_seed_l$i" timeout --kill-after=120 "$outer" bash "$SD/run_ro_seed_lane.sh" "$g" "seedlane$i" $cells \
      || { echo "[seed-launch] lane $i did not start"; exit 6; }
  fi
done <<< "$(echo "$PLAN" | grep '^LANE ')"
exit 0
