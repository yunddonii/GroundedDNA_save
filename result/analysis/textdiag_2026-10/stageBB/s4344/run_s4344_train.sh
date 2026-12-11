#!/usr/bin/env bash
# (2026-11-30, user order item 2b) training of the 6 COCO cells VB2D0L / FZL x seeds 42 43 44 (stop 59), one cell per GPU, in parallel.
# Preflight: generator --check, 6 distinct idle GPUs, /home >= 22528 MiB, no run dir for any tag, source digests recorded (checked again
# at the end). Exit status = number of failed cells (0 = all rc 0); the runner exits with the children's status. Usage:
#   run_s4344_train.sh "<6 gpus>"
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; O=$TD/stageBB/s4344; R=/home/yschoi/GroundedDNA/result
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; GPUS=(${1:-}); LD=$O/out/run
[ ${#GPUS[@]} -eq 6 ] || { echo "need 6 GPUs"; exit 90; }
[ "$(printf '%s\n' "${GPUS[@]}" | sort -u | wc -l)" -eq 6 ] || { echo "GPUs not distinct"; exit 90; }
[ ! -e $LD ] || { echo "$LD exists; this runner runs once"; exit 90; }
cd $O && $PYB/python gen_s4344.py --check || { echo "command check failed"; exit 91; }
apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "nvidia-smi failed"; exit 92; }
for g in "${GPUS[@]}"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g") && [ -n "$u" ] || { echo "uuid query GPU $g failed"; exit 92; }
  printf '%s\n' "$apps" | grep -qF "$u" && { echo "GPU $g busy"; exit 92; }; done
fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -ge 22528 ] || { echo "/home $fm MiB < 22528"; exit 93; }
TAGS=(); for a in VB2D0L FZL; do for s in 42 43 44; do TAGS+=(td1_coco_V6c1fK64apG0PSLT10W15${a}_N59_s$s); done; done
for t in "${TAGS[@]}"; do [ "$(ls -d /home/yschoi/gdna_textdiag/result/*_$t+* $R/*_$t+* 2>/dev/null | wc -l)" -eq 0 ] || { echo "$t: run dir exists"; exit 94; }; done
mkdir -p $LD
SRCS="/home/yschoi/gdna_textdiag/model_siglip2.py /home/yschoi/gdna_textdiag/train_siglip2.py /home/yschoi/gdna_textdiag/config.py /home/yschoi/gdna_textdiag/loss_siglip2.py /home/yschoi/gdna_textdiag/dataloaders.py $TD/stageV8/storage_entry_r7.py $O/cmds/*.cmd"
sha256sum $SRCS > $LD/sources_start.sha256 || exit 95
( cd /home/yschoi/gdna_textdiag && git rev-parse HEAD ) > $LD/HEAD.txt
echo "start $(date '+%F %T %Z') gpus ${GPUS[*]} /home ${fm} MiB" | tee $LD/runner.txt
cell() { local g=$1 t=$2 CMD rc; CMD=$(cat $O/cmds/$t.cmd)
  ( echo "GPU=$g"; echo "CMD=$CMD"; date; cd /home/yschoi/gdna_textdiag
    timeout --kill-after=60 14400 env -u PYTHONPATH -u POSTBIO_DUMP HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$g" GDNA_NUM_SEMANTIC_PARTS=5 $PYB/python ${CMD#python }
    rc=$?; echo "rc=$rc"; date; exit $rc ) > $LD/$t.log 2>&1; rc=$?
  echo "$rc|$t|$g|$(date '+%F %T')" >> $LD/cells.txt; return $rc; }
PIDS=(); for n in 0 1 2 3 4 5; do cell ${GPUS[$n]} ${TAGS[$n]} & PIDS+=($!); sleep 20; done
fail=0; for p in "${PIDS[@]}"; do wait $p || fail=$((fail+1)); done
sha256sum -c --quiet $LD/sources_start.sha256 > $LD/sources_end.txt 2>&1; src=$?
echo "end $(date '+%F %T %Z') failed_cells=$fail sources_unchanged_rc=$src" | tee -a $LD/runner.txt
[ $src -eq 0 ] || fail=$((fail+10))
exit $fail
