#!/usr/bin/env bash
# Addendum TEST-COCO (2026-10-29): wait for the Q10 encode-path controls -> check (a) PC (val mAP@R .62766 +-1e-3, unique .505 +-2e-3, PC1, patch
# fired), (b) mode-D query codes bit-identical to the plain encode, (c) mode-Q10 patch fired and codes differ -> full Q10 encode of the three refit
# finals on a free GPU (never next to another process) -> code counts/shapes -> one-time scoring. Every wait bounded; exits with the failing status.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; O=$TD/stageT/out; R=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
t0=$(date +%s); until grep -q '^rc=' $R/q10ctl_pc.status 2>/dev/null && grep -q '^rc=' $R/q10ctl_enc.status 2>/dev/null; do
  [ $(( $(date +%s) - t0 )) -gt 5400 ] && { echo "controls not finished"; exit 1; }; sleep 30; done
grep -q "deployment router calls patched [1-9]" $R/q10ctl_pc.log || { echo "(a) patch did not fire"; exit 1; }
grep -q '^rc=0' $R/q10ctl_enc.status || { echo "(b/c) control encode failed"; exit 1; }
env -u PYTHONPATH $PY - "$O" "$TD" <<'PYEOF' || exit 1
import json, sys, glob, os
import numpy as np
O, TD = sys.argv[1], sys.argv[2]
pc = json.load(open(f"{O}/q10ctl/pc_q10_pds_s42.json"))
a_ok = abs(pc["PC2"]["tool_mAP_at_R"] - 0.6276594058740552) < 1e-3 and abs(pc["PC2"]["tool_unique"] - 0.505) < 2e-3 and pc["PC1"]["frac_exact"] == 1.0 \
       and pc["PC1"]["min_row_cos"] > 0.99999
print(f"(a) Q10 val mAP@R {pc['PC2']['tool_mAP_at_R']:.5f} vs .62766, unique {pc['PC2']['tool_unique']:.4f} vs .505, PC1 exact {pc['PC1']['frac_exact']} -> {a_ok}")
nm = [os.path.basename(p) for p in glob.glob(f"{O}/q10ctl/D/*__e044")]; assert len(nm) == 1, nm; nm = nm[0]
plain = np.load(f"{TD}/stageT/codes_refit_coco/{nm}/extract_query.npz"); dq = np.load(f"{O}/q10ctl/D/{nm}/extract_query.npz"); qq = np.load(f"{O}/q10ctl/Q10/{nm}/extract_query.npz")
n = dq["base_indices"].shape[0]
b_ok = n == 512 and all(np.array_equal(dq[k], plain[k][:n]) for k in ("base_indices", "codebook_indices", "hash_2bit"))
nd = int((qq["base_indices"] != dq["base_indices"]).any(1).sum())
dd = np.load(f"{O}/q10ctl/D/{nm}/extract_db.npz"); qd = np.load(f"{O}/q10ctl/Q10/{nm}/extract_db.npz"); ndb = int((qd["base_indices"] != dd["base_indices"]).any(1).sum())
c_ok = nd + ndb > 0
print(f"(b) mode-D query codes == plain encode on {n} rows: {b_ok}; (c) Q10 codes differ from D on {nd}/{n} query and {ndb}/{dd['base_indices'].shape[0]} DB images -> {c_ok}")
sys.exit(0 if a_ok and b_ok and c_ok else 1)
PYEOF
grep -q "deployment router calls patched [1-9]" <(sed -n '/mode Q10/p' $R/q10ctl_enc.log) || { echo "(c) patch did not fire in the Q10 smoke"; exit 1; }
echo "controls passed $(date '+%F %T')"
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
t0=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 3 ]; do [ $(( $(date +%s) - t0 )) -gt 7200 ] && { echo "3 free GPUs not available for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
mapfile -t RR < <(ls -d /home/yschoi/GroundedDNA/result/261029+mscoco_setting1_td1_coco_V6c1fK64apG0PSPDTSRF_N44_s4[234]+*/epoch_ckpt/e044); [ ${#RR[@]} -eq 3 ] || { echo "need 3 finals"; exit 1; }
RUNS_="${RR[*]}"
OD=$TD/stageT/codes_refit_coco_q10; [ -e $OD ] && { echo "$OD exists"; exit 1; }; mkdir -p $OD
pids=(); for i in 0 1 2; do
  echo "encode ${RR[$i]##*/td1_coco_} on GPU ${G[$i]} from $(date '+%F %T')"
  env -u PYTHONPATH CUDA_VISIBLE_DEVICES=${G[$i]} OMP_NUM_THREADS=4 GDNA_NUM_SEMANTIC_PARTS=5 timeout 36000 $PY $TD/stageRA/cwm_score.py --mode Q10 -- \
    $TD/stageT/dense_test_codes.py --mode encode --workers 12 --runs ${RR[$i]} --out_dir $OD/part$i > $OD/encode_part$i.log 2>&1 & pids+=($!)
  sleep 20; done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
for i in 0 1 2; do grep -E "^(query|db) |\[cwm\]" $OD/encode_part$i.log; done
[ $rc -eq 0 ] || { echo "an encode part failed"; exit 1; }
for i in 0 1 2; do grep -q "deployment router calls patched [1-9]" $OD/encode_part$i.log || { echo "patch did not fire in part $i"; exit 1; }
  for d in $OD/part$i/*__e044; do mv "$d" $OD/; done; mv $OD/part$i/encode_report.json $OD/encode_report_part$i.json; rmdir $OD/part$i; done
env -u PYTHONPATH $PY - "$OD" <<'PYEOF' || exit 1
import glob, os, sys
import numpy as np
ok = True
for d in sorted(glob.glob(sys.argv[1] + "/*__e044")):
    for sp, n in (("query", 5000), ("db", 107218)):
        z = np.load(f"{d}/extract_{sp}.npz"); b = z["base_indices"]
        good = b.shape == (n, 15) and int(b.min()) >= 0 and int(b.max()) <= 3 and z["hash_2bit"].shape == (n, 30) and int((z["multi_hot_labels"].sum(1) == 0).sum()) == 0
        print(os.path.basename(d)[-50:], sp, b.shape, good); ok = ok and good
sys.exit(0 if ok and len(glob.glob(sys.argv[1] + "/*__e044")) == 3 else 1)
PYEOF
echo "codes verified $(date '+%F %T'); scoring once (addendum TEST-COCO)"
OUT=$O/test_coco_refit_pds_q10.json; [ -e $OUT ] && { echo "$OUT exists"; exit 1; }
env -u PYTHONPATH $PY $TD/stageT/score_test_codes.py --codes_dir $OD --runs $RUNS_ --out $OUT --i_have_the_users_go; rc=$?
echo "scoring rc=$rc $(date '+%F %T')"; exit "$rc"
