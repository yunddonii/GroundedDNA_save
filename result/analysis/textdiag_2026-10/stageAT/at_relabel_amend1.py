"""(2026-12-02, supervision review relayed by groundeddna-78) Wording addendum for AT_RESULTS_20261202: the T2 / T1 labels are
renamed to what was measured; f, the .50 / .20 bounds, all numbers and the v1 JSON / MD stay unchanged. Reads the v1 JSON only.
Usage: at_relabel_amend1.py IN.json OUT.md"""
import json, sys
r = json.load(open(sys.argv[1]))
NEW = {"where (H1-a side)": "teacher-weight substitution reduced the anchor-similarity gap by >= 50 % in 3/3 seeds",
       "what is read (H1-b side)": "teacher-weight substitution reduced the anchor-similarity gap by <= 20 % in 3/3 seeds (incl. negative = more alike)",
       "mixed": "gap reduction between the two bounds in at least one seed"}
L = ["# AT_RESULTS_20261202 — wording addendum 1 (labels only; numbers and v1 files unchanged)", "",
     "The v1 labels \"where (H1-a side)\" / \"what is read (H1-b side)\" are withdrawn as names: they read like causes. Renamed below.",
     "f = (pc(A1) - pc(T2post)) / (pc(A1) - pc(teacher anchors)) is the share of the within-image anchor-similarity gap removed by",
     "replacing the student attention with the teacher post-mask plan weights. It is not a retrieval / SR improvement rate. The",
     "substituted teacher plan is itself broad and W_v was trained under the student's own attention, so T2 also changes the input",
     "distribution of W_v: broad attention, the common component of the patch features and the value map are not separated.", "",
     "`agree` = share of patches whose top slot in the TRAINING-MODE PRE-MASK plan built from the student anchors equals the top slot",
     "of the caption (teacher) pre-mask plan (model output free_plan_agree). It is not deployment post-mask routing accuracy and not",
     "semantic correctness.", "",
     "| cell | closure f (s42 / s43 / s44) | renamed T2 reading | T1 reading |", "|---|---|---|---|"]
for k, v in r["readings"].items():
    t1 = ("all three conditions met in 3/3 seeds at " + v["T1_reading"].split(" at ")[-1]) if v["T1_reading"].startswith("sharpening") \
        else "the three pre-registered conditions not met in 3/3 seeds at any scale"
    L.append(f"| {k}{'' if v['judged'] else ' (reported only)'} | {' / '.join(str(x) for x in v['closure_T2post'])} | {NEW[v['T2_reading']]} | {t1} |")
L += ["", "Observed directions (judged cells, CURRENT and CPD x COCO and NUS): T1 lowered cos to the teacher in all 36 (3 scales x 3 seeds",
      "x 4 cells); T2post raised `agree` in all 12 checkpoints, while cos to the teacher rose on COCO and fell on NUS. These measures are",
      "not combined into one semantic-quality change. Final 15-nt DNA SR / retrieval were not measured."]
open(sys.argv[2], "x").write("\n".join(L) + "\n"); print("\n".join(L))
