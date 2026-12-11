# Addendum R2 chain (2026-10-21): suite10 must pass -> pin amend10 -> wait for free GPUs -> gates G1 (MLP default = addendum-P smoke),
# G1b (addendum-R shared arm = its own first two rows), G2 (R2 5-epoch smoke) -> 9 cells. Stops at the first failed gate.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; C=$PWD/$S/cmds_r2
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh; Q=$TD/stageL/run_queue_main.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
t0=$(date +%s)
until grep -q '^rc=' $RUNS/pdr2_suite10.status 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 7200 ] && { echo "TIMEOUT suite10"; exit 1; }; sleep 30; done
grep -q '^rc=0' $RUNS/pdr2_suite10.status || { echo "suite10 failed"; tail -5 $RUNS/pdr2_suite10.log; exit 1; }
[ ! -s $S/suite10_new_failures.txt ] || { echo "suite10 new failures"; cat $S/suite10_new_failures.txt; exit 1; }
[ -s $S/SOURCE_DIGESTS_amend10.txt ] || awk '{print $2}' $S/SOURCE_DIGESTS_amend9.txt | sort -u | xargs sha256sum > $S/SOURCE_DIGESTS_amend10.txt
sha256sum -c --quiet $S/SOURCE_DIGESTS_amend10.txt || { echo "source changed since the amendment-10 pin"; exit 1; }
echo "pin amend10: $(wc -l < $S/SOURCE_DIGESTS_amend10.txt) files"
slots() { local a=() b=() g u k; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
  if [ "$k" -eq 0 ]; then a+=($g); b+=($g); elif [ "$k" -eq 1 ]; then b+=($g); fi; done
  for g in "${a[@]}"; do echo $g; done; for g in "${b[@]}"; do echo $g; done; }
t1=$(date +%s); mapfile -t SL < <(slots)
until [ ${#SL[@]} -ge 9 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t SL < <(slots); done
mkdir -p $B/cmds_r2; cp $C/*.cmd $B/cmds_r2/
bash $Q ${SL[0]} $B 1800 $C/td1_nus_S2condK64apG0_gateR2m_s42.cmd > $S/gate_r2_g1.log 2>&1 & p1=$!
bash $Q ${SL[1]} $B 1800 $C/td1_nus_S2condK64apG0CA_gateR2_s42.cmd > $S/gate_r2_g1b.log 2>&1 & p2=$!
bash $Q ${SL[2]} $B 3600 $C/td1_nus_S2condK64apG0CAS_smoke5_s42.cmd > $S/gate_r2_g2.log 2>&1 & p3=$!
wait $p1 || { echo "G1 cell failed"; exit 1; }; wait $p2 || { echo "G1b cell failed"; exit 1; }; wait $p3 || { echo "G2 cell failed"; exit 1; }
grep -q "skipped due to error" $B/td1_nus_S2condK64apG0CAS_smoke5_s42.log && { echo "G2: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $B/td1_nus_S2condK64apG0CAS_smoke5_s42.log || { echo "G2: no epoch-checkpoint line"; exit 1; }
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY - <<'PYEOF' || exit 1
import csv, glob, os, sys, torch
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, "/home/yschoi/gdna_textdiag/scripts")
import model_siglip2 as MS; assert MS.__file__.startswith("/home/yschoi/gdna_textdiag/")
from slot_role_probe import parse_args_txt
R = "/home/yschoi/GroundedDNA/result"
def run(tag):
    d = glob.glob(f"{R}/*_{tag}+*"); assert len(d) == 1, (tag, d); return d[0]
def rows(tag): return list(csv.DictReader(open(run(tag) + "/log.csv")))
def same(a, b, n=2):
    tr = [k for k in b[0] if k.startswith("train_")]
    return len(a) >= n and len(b) >= n and all(a[i][k] == b[i][k] for i in range(n) for k in tr)
g1 = same(rows("td1_nus_S2condK64apG0_gateR2m_s42"), rows("td1_nus_S2condK64apG0_smoke_s42"))
g1b = same(rows("td1_nus_S2condK64apG0CA_gateR2_s42"), rows("td1_nus_S2condK64apG0CA_N9_s42"))
print("G1 MLP default reproduces the addendum-P smoke:", g1, "| G1b shared arm reproduces its addendum-R cell (2 rows):", g1b)
rd = run("td1_nus_S2condK64apG0CAS_smoke5_s42"); rs = rows("td1_nus_S2condK64apG0CAS_smoke5_s42"); at = open(rd + "/args.txt").read()
args = parse_args_txt(os.path.join(rd, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
m = MS.SigLIP2SemanticOTModel(args); res = m.load_state_dict(torch.load(os.path.join(rd, "model_state_dict.pth"), map_location="cpu", weights_only=False), strict=False)
sep = len({id(m.text_adapter[i].proj) for i in range(len(m.text_adapter))}) == len(m.text_adapter)
ok = len(rs) == 5 and rs[-1].get("eval_mAP_at_R", "") != "" and "per_slot" in at and sep and not [k for k in res.missing_keys if "backbone." not in k] and not res.unexpected_keys
print("G2 rows", len(rs), "eval mAP@R", rs[-1].get("eval_mAP_at_R"), "separate projections", sep)
sys.exit(0 if (g1 and g1b and ok) else 1)
PYEOF
echo "gates pass $(date '+%F %T')"
q=( "td1_coco_S2listK64apG0CAS_N44_s42" "td1_coco_S2listK64apG0CAS_N44_s43" "td1_coco_S2listK64apG0CAS_N44_s44"
    "td1_nus_S2condK64apG0CAS_N9_s42 td1_flickr_S2condK64apG0CAS_N9_s42" "td1_nus_S2condK64apG0CAS_N9_s43 td1_flickr_S2condK64apG0CAS_N9_s43"
    "td1_nus_S2condK64apG0CAS_N9_s44 td1_flickr_S2condK64apG0CAS_N9_s44" )
n=0; for i in 0 1 2 3 4 5; do files=(); for t in ${q[$i]}; do [ -s $C/$t.cmd ] || { echo "missing $t"; exit 1; }; files+=($C/$t.cmd); n=$((n+1)); done
  $T pdr2_q$i bash $PWD/$Q $i $B 10800 "${files[@]}" | head -1; done
[ $n -eq 9 ] || { echo "expected 9 cells, got $n"; exit 1; }
echo 6 > $S/n_queues_r2.txt; echo "run_pd_r2_chain rc=0 $(date '+%F %T')"; exit 0
