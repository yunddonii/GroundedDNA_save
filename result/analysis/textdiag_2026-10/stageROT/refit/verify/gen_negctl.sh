#!/usr/bin/env bash
# (2026-12-03) negative controls for gen_rotrf.py --check: each mutant runs on its own copy of cmds/ in a scratch dir (the real cmds/ is
# never written). Pass = rc 1 AND a BAD line for exactly the mutated target. Usage: gen_negctl.sh SCRATCH_DIR
set -u
R=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageROT/refit; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
S=$1; [ -n "$S" ] && [ ! -e "$S" ] || { echo "scratch dir must be new"; exit 2; }; mkdir -p "$S"
C=td1_coco_V6c1fK64apG0PSLT10W15CPDRORF_N59_s42; N=td1_nus_V6fK64apG0PSCPDRORF_N59_s42; F=td1_flickr_V6fK64apG0PSCPDRORF_N59_s42
SM=td1_flickr_V6fK64apG0PSCPDRORF_smoke1_s42
all=0
run() { local id=$1 target=$2 expr=$3 d out rc nbad; d=$S/$id; cp -r $R/cmds $d
  case $id in
    N5_extra_file) cp $d/$C.cmd $d/td1_coco_extra.cmd ;;
    *) $PY -I -c 'import sys; p, e = sys.argv[1], sys.argv[2]; t = open(p).read(); n = eval(e, {"t": t}); assert n != t; open(p, "w").write(n)' "$d/$target.cmd" "$expr" || { echo "$id mutation failed"; all=1; return; } ;;
  esac
  out=$($PY -I $R/gen_rotrf.py --check $d); rc=$?
  nbad=$(echo "$out" | grep -c '^BAD'); hit=$(echo "$out" | grep '^BAD' | grep -c -- "$target")
  if [ $rc -eq 1 ] && [ "$nbad" -eq 1 ] && [ "$hit" -eq 1 ]; then echo "DETECTED $id rc=$rc bad=$nbad"; else echo "MISSED $id rc=$rc bad=$nbad hit=$hit"; all=1; fi
  echo "$out" | grep '^BAD' | cut -c1-260; }
run N1_extra_token $C "t.rstrip('\n') + ' --eval\n'"
run N2_stop_58 $N "t.replace('--stop_after_epoch 59', '--stop_after_epoch 58')"
run N3_missing_rank_flag $F "t.replace(' --free_router_readout_rank 192', '')"
run N4_route_data $C "t.replace('--route /home/yschoi/GroundedDNA', '--route /data/yschoi/GroundedDNA')"
run N5_extra_file "files in" ""
run N6_rank_128 $N "t.replace('--free_router_readout_rank 192', '--free_router_readout_rank 128')"
run N7_smoke_stop_2 $SM "t.replace('--stop_after_epoch 1 ', '--stop_after_epoch 2 ')"
run N8_lr_horizon_59 $F "t.replace('--lr_schedule_horizon 60', '--lr_schedule_horizon 59')"
echo "positive (real cmds/):"; $PY -I $R/gen_rotrf.py --check > /dev/null; prc=$?; echo "real check rc=$prc"; [ $prc -eq 0 ] || all=1
echo "negctl $([ $all -eq 0 ] && echo ALL_DETECTED || echo FAILURE)"; exit $all
