# Addendum R chain (2026-10-21): suite9 must pass -> source pin amend9 -> G1 (default command reproduces the addendum-P NUS smoke) and
# G2 (5-epoch arm smoke) -> 9 cells. Stops (rc != 0) at the first failed gate; nothing is launched after it.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; C=$PWD/$S/cmds_r
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh; Q=$TD/stageL/run_queue_main.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
t0=$(date +%s)
until grep -q '^rc=' $RUNS/pdr_suite9.status 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 7200 ] && { echo "TIMEOUT suite9"; exit 1; }; sleep 30; done
grep -q '^rc=0' $RUNS/pdr_suite9.status || { echo "suite9 failed"; tail -5 $RUNS/pdr_suite9.log; exit 1; }
[ ! -s $S/suite9_new_failures.txt ] || { echo "suite9 new failures"; cat $S/suite9_new_failures.txt; exit 1; }
if [ ! -s $S/SOURCE_DIGESTS_amend9.txt ]; then
  { awk '{print $2}' $S/SOURCE_DIGESTS_amend8.txt; echo tests/test_text_adapter_form.py; } | sort -u | xargs sha256sum > $S/SOURCE_DIGESTS_amend9.txt
fi
sha256sum -c --quiet $S/SOURCE_DIGESTS_amend9.txt || { echo "source changed since the amendment-9 pin"; exit 1; }
echo "pin amend9: $(wc -l < $S/SOURCE_DIGESTS_amend9.txt) files"
mkdir -p $B/cmds_r; cp $C/*.cmd $B/cmds_r/
bash $Q 0 $B 1800 $C/td1_nus_S2condK64apG0_gateR_s42.cmd > $S/gate_r_g1.log 2>&1 & p1=$!
bash $Q 1 $B 3600 $C/td1_nus_S2condK64apG0CA_smoke5_s42.cmd > $S/gate_r_g2.log 2>&1 & p2=$!
wait $p1 || { echo "G1 cell failed"; exit 1; }; wait $p2 || { echo "G2 cell failed"; exit 1; }
grep -q "skipped due to error" $B/td1_nus_S2condK64apG0CA_smoke5_s42.log && { echo "G2: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $B/td1_nus_S2condK64apG0CA_smoke5_s42.log || { echo "G2: no epoch-checkpoint line"; exit 1; }
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY - <<'PYEOF' || exit 1
import csv, glob, os, sys, torch
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, "/home/yschoi/gdna_textdiag/scripts")
import model_siglip2 as MS; assert MS.__file__.startswith("/home/yschoi/gdna_textdiag/")
from slot_role_probe import parse_args_txt
R = "/home/yschoi/GroundedDNA/result"
def run(tag):
    d = glob.glob(f"{R}/*_{tag}+*"); assert len(d) == 1, (tag, d); return d[0]
g1, ref = list(csv.DictReader(open(run("td1_nus_S2condK64apG0_gateR_s42") + "/log.csv"))), list(csv.DictReader(open(run("td1_nus_S2condK64apG0_smoke_s42") + "/log.csv")))
tr = [k for k in ref[0] if k.startswith("train_")]
same = len(g1) == len(ref) == 2 and all(g1[i][k] == ref[i][k] for i in range(2) for k in tr)
print("G1 default command reproduces the addendum-P smoke (train columns, 2 rows):", same)
rd = run("td1_nus_S2condK64apG0CA_smoke5_s42"); rows = list(csv.DictReader(open(rd + "/log.csv"))); args_txt = open(rd + "/args.txt").read()
ok = len(rows) == 5 and rows[-1].get("eval_mAP_at_R", "") != "" and "clip_adapter" in args_txt
args = parse_args_txt(os.path.join(rd, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
m = MS.SigLIP2SemanticOTModel(args); res = m.load_state_dict(torch.load(os.path.join(rd, "model_state_dict.pth"), map_location="cpu", weights_only=False), strict=False)
ok = ok and not [k for k in res.missing_keys if "backbone." not in k] and not res.unexpected_keys and type(m.text_adapter[1]).__name__ == "ClipStyleTextAdapter"
print("G2 rows", len(rows), "eval mAP@R", rows[-1].get("eval_mAP_at_R"), "adapter", type(m.text_adapter[1]).__name__, "missing non-backbone", [k for k in res.missing_keys if "backbone." not in k][:3])
sys.exit(0 if (same and ok) else 1)
PYEOF
echo "gates pass $(date '+%F %T')"
q=( "td1_coco_S2listK64apG0CA_N44_s42" "td1_coco_S2listK64apG0CA_N44_s43" "td1_coco_S2listK64apG0CA_N44_s44"
    "td1_nus_S2condK64apG0CA_N9_s42 td1_flickr_S2condK64apG0CA_N9_s42" "td1_nus_S2condK64apG0CA_N9_s43 td1_flickr_S2condK64apG0CA_N9_s43"
    "td1_nus_S2condK64apG0CA_N9_s44 td1_flickr_S2condK64apG0CA_N9_s44" )
n=0; for i in 0 1 2 3 4 5; do files=(); for t in ${q[$i]}; do [ -s $C/$t.cmd ] || { echo "missing $t"; exit 1; }; files+=($C/$t.cmd); n=$((n+1)); done
  $T pdr_q$i bash $PWD/$Q $i $B 10800 "${files[@]}" | head -1; done
[ $n -eq 9 ] || { echo "expected 9 cells, got $n"; exit 1; }
echo 6 > $S/n_queues_r.txt; echo "run_pd_r_chain rc=0 $(date '+%F %T')"; exit 0
