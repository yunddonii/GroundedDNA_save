#!/usr/bin/env bash
# S0 chain (bounded): wait for the pooled features, run the Flickr/NUS probe ceilings, wait for COCO's, summarise, bundle.
set -u; cd /home/yschoi/gdna_textdiag || exit 90
RUNS=/data/yschoi/gdna_p3exec_authority/runs; S0=result/analysis/textdiag_2026-10/stageS0
MA=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS0_input_diagnostics_20261009
wait_status() { local s=$RUNS/$1.status t0=$(date +%s); until [ -s "$s" ] && grep -q '^rc=' "$s"; do
  [ $(( $(date +%s) - t0 )) -gt "$2" ] && { echo "TIMEOUT waiting for $1"; return 3; }; sleep 30; done; echo "$1: $(tr '\n' ' ' < $s)"; }
wait_status s0_pooled 5400
bash $S0/run_d3.sh flickr25k flickr25k_clip_tokens flickr25k_qwen3_v4_trainset flickr25k_v4 & p1=$!
bash $S0/run_d3.sh nuswide nuswide_clip_tokens nuswide_qwen3_v4_trainset nuswide_v4 & p2=$!
wait $p1; echo "flickr d3 rc=$?"; wait $p2; echo "nus d3 rc=$?"
wait_status s0_d3_coco 5400
/home/yschoi/.conda/envs/dna_hashing/bin/python $S0/s0_summary.py > $S0/s0_summary.log 2>&1; echo "summary rc=$?"
mkdir -p $MA && cp -r $S0/PREREGISTRATION.md $S0/SUMMARY.md $S0/*.json $S0/*.npz $S0/*.py $S0/*.sh $S0/d3 $MA/ 2>/dev/null
for n in s0_d7 s0_d7c s0_pooled s0_d3_coco; do cp $RUNS/$n.log $MA/$n.log 2>/dev/null; done; cp $S0/pooled_*.log $MA/ 2>/dev/null
echo DONE
