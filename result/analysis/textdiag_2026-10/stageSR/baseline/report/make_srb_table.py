"""Read-only table builder for SRB-s42 (run 2026-11-26), v2 (supervision 2026-11-26 review; v1 kept as make_srb_table_v1_a65d12b5.py).
Reads: SRB_s42.json (all performance values, supports, chance, coverage, bootstrap intervals, observed-axis counts),
the 15 extraction sidecars (epoch, protocol last epoch, checkpoint sha256) and manifest v2 (status of rows not scored).
No score is recomputed. Derived only: interval class from the exact lo / hi, and pair ratios from the json's counts / rates."""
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
def cls(d): return "▲" if d["lo"] > 0 else ("▼" if d["hi"] < 0 else "○")
def ci(d): return "NA" if d is None or d.get("diff") is None else f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] {cls(d)}"
def ci6(d): return f"{d['diff']:+.6f} [{d['lo']:+.6f}, {d['hi']:+.6f}] {cls(d)}"
L = []
L.append("# SRB-s42 — MS-COCO A-layer comparison, CURRENT s42 vs 9 unsupervised binary baselines (15 checkpoint rows)\n")
L.append(f"Sources: performance values, supports, chance, coverage and intervals from `out_s42/score/SRB_s42.json` sha256 {hashlib.sha256(raw).hexdigest()} (run 2026-11-26 14:52:38–14:53:59 KST, rc 0). Epoch, protocol-last-epoch and checkpoint sha256 from the extraction sidecars; the status of rows not scored from manifest v2. No score is recomputed.\n")
L.append("**Status.** " + j["label"] + ". " + j["scope"] + ". Non-inferiority: " + j["non_inferiority"] + ".\n")
L.append("- Distances: baselines use their native 30-bit code with bit Hamming (0..30); CURRENT uses the final BIOG 15-nt DNA with nucleotide Hamming (0..15). The stored bit budget is the same (30); the distance definitions are not.")
L.append("- E* rows were chosen by the D6 raw-15 rule on these same 1,000 validation queries; CURRENT was also exposed to this selection-validation set. No assumption that the two selection biases are equal or cancel.")
L.append("- Δ = CURRENT s42 − baseline. Intervals: paired query bootstrap (1,000, seed 0), conditional on the fixed 1,000 queries, uncorrected for the many comparisons; they do not cover checkpoint-selection or seed uncertainty.")
L.append("- 15 checkpoint rows = 9 methods (E* + last-saved), not 15 independent methods. The same 30-bit storage budget is not the same distance definition.")
L.append("- Features: substitute CLIP features (sha256 457da7b3…, one identity for all 15 rows). The OH e199 anchor is a comparison observed on that OH head and this fixed population; it is not a bound for other heads or populations. OH's ±1 output is not evidence of internal latent-margin stability.\n")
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
L.append("Class from the exact interval ends: ▲ lower end > 0, ▼ upper end < 0, ○ contains 0. A printed +0.000 / −0.000 end is rounding; read the class mark (e.g. SDC O: E* lo +0.000336 ▲, last-saved lo −0.000077 ○). Each row is its own fixed checkpoint; the E* and last-saved rows are reported separately and neither is a new selection.\n")
L.append("| row | " + " | ".join(f"Δ AP {a}" for a in AX) + " | " + " | ".join(f"Δ {g}" for g in GR) + " |")
L.append("|---|" + "---|" * (len(AX) + len(GR)))
for n in rows:
    d = j["delta_bootstrap"][n]
    L.append(f"| {n} | " + " | ".join(ci(d.get(f"A/{a}/ap")) for a in AX) + " | " + " | ".join(ci(d.get(f"A/graded/{g}")) for g in GR) + " |")
L.append("")
L.append("### 3b. Where the E* and last-saved rows of the same method fall in a different interval class\n")
L.append("| method | metric | E* Δ [interval] | last-saved Δ [interval] |")
L.append("|---|---|---|---|")
nflip = 0
for meth, roles in ORDER:
    if f"{meth}_estar" in j["delta_bootstrap"] and f"{meth}_final" in j["delta_bootstrap"]:
        a_, b_ = j["delta_bootstrap"][f"{meth}_estar"], j["delta_bootstrap"][f"{meth}_final"]
        for met in a_:
            if cls(a_[met]) != cls(b_[met]):
                L.append(f"| {meth} | {met} | {ci6(a_[met])} | {ci6(b_[met])} |"); nflip += 1
L.append(f"\n{nflip} metric(s) differ; methods with both rows scored: cibhash, cimon, bihalf, oh, sdc_paper, hhch (mls3rduh / greedyhash final = same_as_estar, crovca final NA). A statement about a method's E* row does not carry over to its last-saved row.\n")
L.append("## 4. Secondary: P@10 / P@100 per axis (values)\n")
L.append("| row | " + " | ".join(f"P@10 {a}" for a in AX) + " | " + " | ".join(f"P@100 {a}" for a in AX) + " |")
L.append("|---|" + "---|" * (2 * len(AX)))
for n in ["CURRENT_s42"] + rows:
    A = j["models"][n]["A"]
    L.append(f"| {n} | " + " | ".join(f3(A[a]["p10"]) for a in AX) + " | " + " | ".join(f3(A[a]["p100"]) for a in AX) + " |")
L.append("| chance | " + " | ".join(f3(CUR[a]["p10_chance"]) for a in AX) + " | " + " | ".join(f3(CUR[a]["p100_chance"]) for a in AX) + " |")
L.append("")
L.append("## 5. Coverage (same for every row)\n")
L.append("| axis | query coverage (support) | queries without judged gallery | judged query-gallery pairs (of 9,000,000) | elements / observed row |")
L.append("|---|---|---|---|---|")
for a, c in j["models"]["CURRENT_s42"]["coverage"].items():
    L.append(f"| {a} | {c['coverage']:.3f} ({CUR[a]['ap_n']}) | {c['queries_without_judged_gallery']} | {100*(1-c['judged_exclusion_rate_mean']):.4f} % | {c['elements_per_observed_row_mean']:.2f} |")
G = CUR["graded"]["observed_axis_count_distribution"]; gt = sum(G.values())
L.append("\nJudged-pair share = 1 − judged_exclusion_rate_mean, where the json's rate is the mean over the full 1,000 × 9,000 judged mask. An unobserved pair means the axis was not judged for that pair; it does not mean the element is absent.")
L.append("\nGraded nDCG: all 1,000 queries are scored (axes " + ", ".join(CUR["graded"]["axes"]) + "), but over the 9,000,000 pairs the number of observed axes is " + ", ".join(f"{k}: {100*v/gt:.4f} %" for k, v in sorted(G.items(), key=lambda x: int(x[0]))) + ". Graded coverage 100 % therefore does not mean that action and location were judged for every pair.")
L.append("\nO-p is the sensitivity of O; A1 / L1 are ≥1-caption sensitivities of A / L (not independent axes).\n")
L.append("## 6. Direction counts over the 15 rows (uncorrected descriptive counts, not a test)\n")
L.append("| metric | interval above 0 | contains 0 | below 0 |")
L.append("|---|---|---|---|")
for k, v in j["direction_counts"].items():
    L.append(f"| {k} | {v['interval_above_0']} | {v['interval_contains_0']} | {v['interval_below_0']} |")
open(OUT, "w").write("\n".join(L) + "\n")
print("wrote", OUT)
