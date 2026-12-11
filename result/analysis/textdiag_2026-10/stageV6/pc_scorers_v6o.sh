#!/usr/bin/env bash
# Scorer checks for the COCO v6 mode v6o (2026-10-22), on the stored COCO addendum-P scores of td1_coco_S2listK64apG0_N44_s42 e044 (copy of
# pc_scorers_v6.sh): default s2l / list modes reproduce the stored outputs; v6o on relabelled inputs (slot 3 renamed C_action, global dropped,
# reference SLOT_MAP with v6 names, slot 2 C_other_things) with the old action rule reproduces them exactly. Original header:
# Scorer checks for the axes_v6 modes (2026-10-22), on the stored NUS addendum-P scores of td1_nus_S2condK64apG0_N9_s42 e009:
#  (1) default modes reproduce the stored outputs (gstrat --axes s2c, matrix --slot2 condition, decoding --slot2_field C_condition);
#  (2) the v6 modes on RELABELLED inputs (reference SLOT_MAP with v6 names, caption file with C_activity_or_relation -> C_action) and the old
#      action rule (a3_v2_v6c.ACTION_KIND = "verb") reproduce the same stored outputs: only names differ, so every number must match.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; P=$TD/precheck; V=$TD/stageV6; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
REF=/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_s2list; CAPF=$REF/captions_s2v3v5p.jsonl
E=/home/yschoi/GroundedDNA/result/261020+mscoco_setting1_td1_coco_S2listK64apG0_N44_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e044
N=mscoco_setting1_td1_coco_S2listK64apG0_N44_s42__e044
O=${1:?out dir}; mkdir -p $O/ref
[ -d "$E" ] || { echo "missing $E"; exit 1; }
for f in $(ls $REF); do [ "$f" = SLOT_MAP.json ] || [ -e $O/ref/$f ] || ln $REF/$f $O/ref/$f; done
$PY - "$O" "$CAPF" <<'EOF'
import json, sys
o, capf = sys.argv[1], sys.argv[2]
json.dump({"slots": ["PLACEHOLDER_ZEROS", "C_primary_object", "C_other_things", "C_action", "C_scene_type"], "note": "pc relabel"}, open(f"{o}/ref/SLOT_MAP.json", "w"))
with open(f"{o}/captions_relabel.jsonl", "w") as fo:
    for l in open(capf):
        r = json.loads(l); c = r.get("codebook_texts") or {}
        r["codebook_texts"] = {("C_action" if k == "C_activity_or_relation" else k): v for k, v in c.items() if k != "C_global"}
        fo.write(json.dumps(r) + "\n")
EOF
W="import sys; sys.path[:0]=['$PWD/$TD','$PWD/$TD/stageS2','$PWD/$TD/stageS0']; import a3_v2_v6o; a3_v2_v6o.ACTION_KIND='verb'; import runpy;"
CO="--boot 200 --oracle_mix 0.0 1.0 --result_dir $E"
( $ENVR timeout 2400 $PY $P/global_stratified.py --axes s2l $CO --caption_file $CAPF --reference_text_cache $REF --out $O/gs_default.json > $O/gs_default.log 2>&1; echo "gs_default rc=$?" ) &
( $ENVR timeout 2400 $PY -c "$W sys.argv=['global_stratified.py','--axes','v6o',*'$CO'.split(),'--caption_file','$O/captions_relabel.jsonl','--reference_text_cache','$O/ref','--out','$O/gs_v6.json']; runpy.run_path('$P/global_stratified.py', run_name='__main__')" > $O/gs_v6.log 2>&1; echo "gs_v6 rc=$?" ) &
( $ENVR timeout 2400 $PY $S/slot_axis_matrix.py --slot2 list $CO --caption_file $CAPF --reference_text_cache $REF --out $O/mx_default.json > $O/mx_default.log 2>&1; echo "mx_default rc=$?" ) &
( $ENVR timeout 2400 $PY -c "$W sys.argv=['slot_axis_matrix.py','--slot2','v6o',*'$CO'.split(),'--caption_file','$O/captions_relabel.jsonl','--reference_text_cache','$O/ref','--out','$O/mx_v6.json']; runpy.run_path('$S/slot_axis_matrix.py', run_name='__main__')" > $O/mx_v6.log 2>&1; echo "mx_v6 rc=$?" ) &
( $ENVR timeout 2400 $PY $S/codon_word_decoding.py --slot2_field C_other_things --result_dir $E --caption_file $CAPF --out $O/dec_default.json > $O/dec_default.log 2>&1; echo "dec_default rc=$?" ) &
( $ENVR timeout 2400 $PY $S/codon_word_decoding.py --slot2_field C_other_things --slot3_field C_action --result_dir $E --caption_file $O/captions_relabel.jsonl --out $O/dec_v6.json > $O/dec_v6.log 2>&1; echo "dec_v6 rc=$?" ) &
wait
$PY - "$O" "$S" "$N" <<'EOF'
import json, sys
o, s, n = sys.argv[1:4]
SKIP = {"result_dir", "caption_file", "caption_sha256", "reference_text_cache", "module_provenance", "seconds", "elapsed_s", "time"}
def norm(x):
    if isinstance(x, dict):
        return {k: norm(v) for k, v in x.items() if k not in SKIP}
    if isinstance(x, list):
        return [norm(v) for v in x]
    return x
def load(p, rename=False):
    t = open(p).read()
    if rename:
        t = t.replace('"C_action"', '"C_activity_or_relation"').replace('"PLACEHOLDER_ZEROS"', '"C_global"')
    return norm(json.loads(t))
ok = True
for kind, stored in (("gs", f"{s}/p_coco/gstrat/{n}.json"), ("mx", f"{s}/p_coco/matrix/{n}.json"), ("dec", f"{s}/p_coco/decoding/{n}.json")):
    ref = load(stored)
    for mode in ("default", "v6"):
        try:
            got = load(f"{o}/{kind}_{mode}.json", rename=(mode == "v6"))
        except Exception as e:
            print(kind, mode, "MISSING", e); ok = False; continue
        same = got == ref
        if not same:
            diff = [k for k in set(ref) | set(got) if ref.get(k) != got.get(k)]
            print(kind, mode, "DIFFERS in", diff[:8]); ok = False
        else:
            print(kind, mode, "identical to the stored output")
print("ALL SCORER CHECKS PASS" if ok else "SCORER CHECKS FAILED")
sys.exit(0 if ok else 1)
EOF
exit $?
