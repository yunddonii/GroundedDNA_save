"""Read-only table builder for SRB-s42 (run 2026-11-26). Reads SRB_s42.json, the 15 sidecars and manifest v2; writes one markdown.
No recomputation: every number is copied from SRB_s42.json (values, supports, chance, coverage, bootstrap intervals)."""
import json, sys, hashlib, os
B = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline"
OUT = sys.argv[1]
J = f"{B}/out_s42/score/SRB_s42.json"
raw = open(J, "rb").read(); j = json.loads(raw)
man = json.load(open(f"{B}/manifest/SRB_MANIFEST_s42_v2.json"))
AX = ["O", "O-p", "A", "L", "A1", "L1"]; GR = ["ndcg10", "ndcg100", "ndcg1000"]
ORDER = [("cibhash", ["estar", "final"]), ("cimon", ["estar", "final"]), ("mls3rduh", ["estar", "final"]), ("greedyhash", ["estar", "final"]),
         ("bihalf", ["estar", "final"]), ("oh", ["estar", "final"]), ("sdc_paper", ["estar", "final"]), ("hhch", ["estar", "final"]), ("crovca", ["estar", "final"])]
MKEY = {"sdc_paper": "sdc_paper"}
def side(n):
    p = f"{B}/out_s42/anchor/{n}.json" if n == "oh_final" else f"{B}/out_s42/extract14/{n}.json"
    return json.load(open(p))
def f3(x): return "NA" if x is None else f"{x:.3f}"
def ci(d): return "NA" if d is None or d.get("diff") is None else f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"
L = []
L.append("# SRB-s42 — MS-COCO A-layer comparison, CURRENT s42 vs 9 unsupervised binary baselines (15 checkpoint rows)\n")
L.append(f"Source: `out_s42/score/SRB_s42.json` sha256 {hashlib.sha256(raw).hexdigest()} (run 2026-11-26 14:52:38–14:53:59 KST, rc 0). Every number below is copied from it.\n")
L.append("**Status.** " + j["label"] + ". " + j["scope"] + ". Non-inferiority: " + j["non_inferiority"] + ".\n")
L.append("- Distances: baselines use their native 30-bit code with bit Hamming (0..30); CURRENT uses the final BIOG 15-nt DNA with nucleotide Hamming (0..15). The stored bit budget is the same (30); the distance definitions are not.")
L.append("- E* rows were chosen by the D6 raw-15 rule on these same 1,000 validation queries; CURRENT was also exposed to this selection-validation set. No assumption that the two selection biases are equal or cancel.")
L.append("- Δ = CURRENT s42 − baseline. Intervals: paired query bootstrap (1,000, seed 0), conditional on the fixed 1,000 queries, uncorrected for the many comparisons; they do not cover checkpoint-selection or seed uncertainty.")
L.append("- Features: substitute CLIP features (sha256 457da7b3…, one identity for all 15 rows); the OH e199 anchor bounds only that head.\n")
L.append("## 1. Rows, roles and epochs\n")
L.append("| method | row | epoch | protocol last epoch | is last | checkpoint sha256 (new observation unless noted) |")
L.append("|---|---|---|---|---|---|")
rows = []
for meth, roles in ORDER:
    mm = man["methods"][meth if meth != "sdc_paper" else [k for k in man["methods"] if k.startswith("sdc")][0]]
    for r in roles:
        n = f"{meth}_{r}"
        if n in j["models"]:
            s = side(n); rows.append(n)
            note = " (matches 11-09 record)" if s.get("recorded_sha256_match") else ""
            L.append(f"| {meth} | {'E*' if r=='estar' else 'last-saved'} | {s['epoch']} | {s['protocol_last_epoch']} | {s['is_protocol_last_epoch']} | {s['checkpoint_sha256'][:12]}…{note} |")
        else:
            st = mm.get(r, {}); why = st.get("status", "?") + ("; " + st["reason"] if st.get("reason") else "")
            L.append(f"| {meth} | last-saved | — | — | — | not scored separately: {why} |")
L.append("")
CUR = j["models"]["CURRENT_s42"]["A"]
L.append("## 2. AP@R (R 5000) per axis and graded nDCG — values\n")
L.append("| row | " + " | ".join(f"AP {a}" for a in AX) + " | " + " | ".join(GR) + " |")
L.append("|---|" + "---|" * (len(AX) + len(GR)))
for n in ["CURRENT_s42"] + rows:
    A = j["models"][n]["A"]
    L.append(f"| {n} | " + " | ".join(f3(A[a]["ap"]) for a in AX) + " | " + " | ".join(f3(A["graded"][g]) for g in GR) + " |")
L.append("| chance | " + " | ".join(f3(CUR[a]["ap_chance"]) for a in AX) + " | " + " | ".join(f3(CUR["graded"][g + "_chance"]) for g in GR) + " |")
L.append("| support (queries) | " + " | ".join(str(CUR[a]["ap_n"]) for a in AX) + " | " + " | ".join(str(CUR["graded"][g + "_n"]) for g in GR) + " |")
L.append("")
L.append("## 3. Δ = CURRENT − baseline, AP@R per axis and nDCG (paired bootstrap 95 % interval, uncorrected)\n")
L.append("| row | " + " | ".join(f"Δ AP {a}" for a in AX) + " | " + " | ".join(f"Δ {g}" for g in GR) + " |")
L.append("|---|" + "---|" * (len(AX) + len(GR)))
for n in rows:
    d = j["delta_bootstrap"][n]
    L.append(f"| {n} | " + " | ".join(ci(d.get(f"A/{a}/ap")) for a in AX) + " | " + " | ".join(ci(d.get(f"A/graded/{g}")) for g in GR) + " |")
L.append("")
L.append("## 4. Secondary: P@10 / P@100 per axis (values)\n")
L.append("| row | " + " | ".join(f"P@10 {a}" for a in AX) + " | " + " | ".join(f"P@100 {a}" for a in AX) + " |")
L.append("|---|" + "---|" * (2 * len(AX)))
for n in ["CURRENT_s42"] + rows:
    A = j["models"][n]["A"]
    L.append(f"| {n} | " + " | ".join(f3(A[a]["p10"]) for a in AX) + " | " + " | ".join(f3(A[a]["p100"]) for a in AX) + " |")
L.append("| chance | " + " | ".join(f3(CUR[a]["p10_chance"]) for a in AX) + " | " + " | ".join(f3(CUR[a]["p100_chance"]) for a in AX) + " |")
L.append("")
L.append("## 5. Coverage (same for every row)\n")
L.append("| axis | coverage | queries without judged gallery | judged-exclusion rate (mean) | elements / observed row |")
L.append("|---|---|---|---|---|")
for a, c in j["models"]["CURRENT_s42"]["coverage"].items():
    L.append(f"| {a} | {c['coverage']:.3f} | {c['queries_without_judged_gallery']} | {c['judged_exclusion_rate_mean']:.3f} | {c['elements_per_observed_row_mean']:.2f} |")
L.append("\nO-p is the sensitivity of O; A1 / L1 are ≥1-caption sensitivities of A / L (not independent axes).\n")
L.append("## 6. Direction counts over the 15 rows (uncorrected descriptive counts, not a test)\n")
L.append("| metric | interval above 0 | contains 0 | below 0 |")
L.append("|---|---|---|---|")
for k, v in j["direction_counts"].items():
    L.append(f"| {k} | {v['interval_above_0']} | {v['interval_contains_0']} | {v['interval_below_0']} |")
open(OUT, "w").write("\n".join(L) + "\n")
print("wrote", OUT)
