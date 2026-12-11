#!/usr/bin/env bash
# TE launcher (2026-12-12; supervision TE_training_package_review_20261212 findings TE-LAUNCH-PREFLIGHT and TE-PRESERVE-SR-LOG).
# A bounded preamble around the ONE launch of the pinned chain_te.sh; chain_te.sh, run_te.sh and PINS_TE.txt are not changed.
#   launch_te.sh <key> "<4 GPUs for the smoke>" "<6 GPUs for the cells>" [--dry]
# Before tmux is called, every item below must hold (any failure exits nonzero, writes nothing, launches nothing):
#   K  <key> is exactly KEY; the one-shot marker launch/TE_key_consumed.json does not exist yet;
#   P  PINS_TE.txt has the reviewed sha (PIN_SHA) and verifies (sha256sum --check); chain_te.sh has the reviewed sha (CHAIN_SHA);
#   D  /home free >= 51,200 MiB now (run_te.sh re-checks the same floor at the cells start);
#   G  4 smoke GPUs and 6 cell GPUs, each list distinct, every index valid, no compute app on any of them;
#   A  every downstream output absent: out/ (smoke, cells, table), sr/out, sr/te_sr_manifest.json (+ .tmp), sr/PINS_TESR.txt / .json
#      (+ .tmp), sr/run_te_sr.log, sr/run_te_sr.rc, sr/TE_RESULTS_*, any BU0TE* run dir (smoke or N59) in the main or worktree result/,
#      any tmux record te_chain_*.
# Then (not with --dry): the marker is created EXCLUSIVELY (key, time, PIN / chain / launcher sha, GPU lists, free MiB, GPU snapshot, the
# absence list) and tmux_local_run.sh te_chain_<date> bash chain_te.sh "<4>" "<6>" is called once; its output goes to
# launch/TE_launch_tmux.txt (exclusive). --dry runs K (except the marker write), P, D, G, A and prints the would-be command.
# rc: 2 usage / wrong key; 3 pins / chain identity; 4 disk; 5 GPU; 6 an output exists; 7 marker exists or not writable; 8 tmux failed.
set -uo pipefail
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
L=$TD/stageTE
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
R=/home/yschoi/GroundedDNA/result; WR=/home/yschoi/gdna_textdiag/result
KEY=TE_chain_once_20261212
PIN_SHA=78305581dc9dd481bd15ccaffbf7fb0217027469f6e28bc4022c89bc52071ea5
CHAIN_SHA=6ff7668e6ccb3942f73c348a516a914454e9b45b34959195011b269708ef7f5c
FLOOR=51200
MARK=$L/launch/TE_key_consumed.json
SESSION=te_chain_$(date '+%Y%m%d')
[ $# -eq 3 ] || [ $# -eq 4 ] && { [ $# -eq 3 ] || [ "$4" = "--dry" ]; } || { echo "usage: launch_te.sh <key> \"G G G G\" \"G G G G G G\" [--dry]"; exit 2; }
DRY=0; [ $# -eq 4 ] && DRY=1
[ "$1" = "$KEY" ] || { echo "[launch] wrong key"; exit 2; }
[ ! -e "$MARK" ] && [ ! -L "$MARK" ] || { echo "[launch] key marker exists: the key was already used; refused"; exit 7; }
# P
[ "$(sha256sum $L/PINS_TE.txt | cut -c1-64)" = "$PIN_SHA" ] || { echo "[launch] PINS_TE.txt is not the reviewed file"; exit 3; }
( cd / && timeout --kill-after=30 1800 sha256sum --check --strict --quiet $L/PINS_TE.txt ) || { echo "[launch] PINS_TE does not verify"; exit 3; }
[ "$(sha256sum $L/chain_te.sh | cut -c1-64)" = "$CHAIN_SHA" ] || { echo "[launch] chain_te.sh is not the reviewed file"; exit 3; }
# D
dfo=$(timeout 60 df -k --output=avail /home) || { echo "[launch] df failed"; exit 4; }
fm=$(printf '%s\n' "$dfo" | tail -1 | tr -d ' ')
[[ "$fm" =~ ^[0-9]+$ ]] && [ $((fm / 1024)) -ge $FLOOR ] || { echo "[launch] /home free '${fm}' KiB < $FLOOR MiB"; exit 4; }
FREE=$((fm / 1024))
# G
read -ra GS <<< "$2"; read -ra GC <<< "$3"
[ ${#GS[@]} -eq 4 ] && [ ${#GC[@]} -eq 6 ] || { echo "[launch] need 4 smoke GPUs and 6 cell GPUs"; exit 5; }
VALID=$(timeout 60 nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ') || { echo "[launch] GPU index query failed"; exit 5; }
APPS=$(timeout 60 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "[launch] GPU app query failed"; exit 5; }
for list in "${GS[*]}" "${GC[*]}"; do
  [ "$(printf '%s\n' $list | sort -u | wc -l)" -eq "$(printf '%s\n' $list | wc -l)" ] || { echo "[launch] a GPU is given twice in '$list'"; exit 5; }
done
for g in "${GS[@]}" "${GC[@]}"; do
  [[ "$g" =~ ^[0-9]+$ ]] && echo "$VALID" | grep -qx "$g" || { echo "[launch] not a GPU index: $g"; exit 5; }
  u=$(timeout 60 nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g") && [ -n "$u" ] || { echo "[launch] GPU $g uuid query failed"; exit 5; }
  ! echo "$APPS" | grep -q "$u" || { echo "[launch] GPU $g busy"; exit 5; }
done
# A
ABS=($L/out $L/sr/out $L/sr/te_sr_manifest.json $L/sr/te_sr_manifest.json.tmp $L/sr/PINS_TESR.txt $L/sr/PINS_TESR.json
     $L/sr/PINS_TESR.txt.tmp $L/sr/PINS_TESR.json.tmp $L/sr/run_te_sr.log $L/sr/run_te_sr.rc)
for p in "${ABS[@]}"; do [ ! -e "$p" ] && [ ! -L "$p" ] || { echo "[launch] $p exists; refused"; exit 6; }; done
[ -z "$(ls -d $L/sr/TE_RESULTS_* 2>/dev/null)" ] || { echo "[launch] a TE_RESULTS file exists; refused"; exit 6; }
[ -z "$(ls -d $R/*BU0TE* $WR/*BU0TE* 2>/dev/null)" ] || { echo "[launch] a BU0TE* run dir exists; refused"; exit 6; }
[ -z "$(ls -d $L/tmux/te_chain_* 2>/dev/null)" ] || { echo "[launch] a te_chain tmux record exists; refused"; exit 6; }
CMD=(bash $L/chain_te.sh "$2" "$3")
echo "[launch] preconditions hold $(date '+%F %T %Z'): pins $PIN_SHA verified; chain $CHAIN_SHA; /home free $FREE MiB (floor $FLOOR); smoke GPUs ${GS[*]}; cell GPUs ${GC[*]}; ${#ABS[@]} paths + TE_RESULTS_* + BU0TE* run dirs + te_chain records absent"
if [ $DRY -eq 1 ]; then
  echo "[launch] dry: would consume $KEY and run: GDNA_TMUX_STATE_DIR=$L/tmux $TD/stageT2CT/tmux_local_run.sh $SESSION ${CMD[*]}"
  exit 0
fi
mkdir -p $L/launch || { echo "[launch] cannot create launch/"; exit 7; }
SNAP=$(timeout 60 nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader)
timeout 60 $PY -I - "$MARK" "$KEY" "$PIN_SHA" "$CHAIN_SHA" "$(sha256sum "$0" | cut -c1-64)" "$2" "$3" "$FREE" "$SNAP" "$SESSION" "${ABS[*]}" <<'KEYEOF' \
  || { echo "[launch] key marker exists or not writable; refused"; exit 7; }
import json, sys, time
p, key, pin, chain, launcher, gs, gc, free, snap, session, absent = sys.argv[1:12]
json.dump({"key": key, "consumed_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "pins_te_sha256": pin, "chain_sha256": chain,
           "launcher_sha256": launcher, "smoke_gpus": gs.split(), "cell_gpus": gc.split(), "home_free_mib": int(free),
           "floor_mib": 51200, "gpu_snapshot": snap.splitlines(), "tmux_session": session,
           "absent_checked": absent.split() + ["sr/TE_RESULTS_*", "BU0TE* run dirs (main + worktree result/)", "tmux/te_chain_*"]},
          open(p, "x"), indent=1)
print(f"[launch] key consumed -> {p}")
KEYEOF
( set -o noclobber; GDNA_TMUX_STATE_DIR=$L/tmux $TD/stageT2CT/tmux_local_run.sh $SESSION "${CMD[@]}" > $L/launch/TE_launch_tmux.txt 2>&1 ); trc=$?
cat $L/launch/TE_launch_tmux.txt
[ $trc -eq 0 ] && grep -q '^STARTED' $L/launch/TE_launch_tmux.txt || { echo "[launch] tmux launch failed (rc $trc); the key is consumed"; exit 8; }
echo "[launch] launched $(date '+%F %T %Z') session $SESSION"
exit 0
