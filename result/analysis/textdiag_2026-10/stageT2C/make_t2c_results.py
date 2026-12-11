"""Read-only summary of the T2C main run (out/run1). Writes T2C_RESULTS_TABLES_20261129.md. No recomputation:
every number is copied from score_<entry>.json / T2C_VERDICT.json. Written after the run finished (2026-11-29)."""
import hashlib
import json
import os
import sys

O = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2C/out/run1"
OUT = sys.argv[1]
AXES = {"coco": ["O", "O-p", "A", "L"], "nus": ["object", "scene"], "flickr": ["object", "scene"]}
JUDGED = {"coco": ["O", "A", "L"], "nus": ["object", "scene"], "flickr": []}


def f(x, n=4):
    return "NA" if x is None else f"{x:+.{n}f}"


def ci(d, n=4):
    return f"{f(d['diff'], n)} [{f(d['lo'], n)}, {f(d['hi'], n)}]"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


V = json.load(open(f"{O}/T2C_VERDICT.json"))
L = ["# T2C main run — tables (read-only copy of out/run1; seed 42; validation query x opt_train gallery)", "",
     f"Source: `{O}`. T2C_VERDICT.json sha256 {sha(O + '/T2C_VERDICT.json')}.",
     "Intervals: paired bootstrap over query rows, 1,000 draws, seed 0, uncorrected. Pair metrics bootstrap summed counts.",
     "W = distance-weighted top-2 mix, E = equal .5/.5 (report only), R = random second codeword (3 draws pooled), K1 = original top-1.",
     "",
     "**Reading notes (added 2026-11-29 13:21 KST after supervision review groundeddna-4b / c8; numbers unchanged; v1 of this "
     "file preserved as T2C_RESULTS_TABLES_20261129_v1_765a54c1.md; full corrections in docs/MODI_PROJECT_LOG.md, T2C main1 entry, "
     "paragraph '감독 결과 검토 반영 (12:52)').**",
     "- (a) In the rule-E rows of the verdict tables, M1 reuses W − R (t2c_verdict.py:37). It is NOT E − R and is not independent "
     "evidence of neighbour specificity for E; read E only through its E − K1 values.",
     "- (b) The 'between' share is the endpoint-inclusive condition d_H(mix, c(k1)) + d_H(mix, c(k2)) = d_H(c(k1), c(k2)) on the "
     "raw codons before BIOG (t2c_rules.py:66-68); a codon equal to c(k2) counts. It is not proof of a semantic interior point.",
     "- (c) W − R changes the second candidate and the mixing weight together; the raw mix -> argmax -> BIOG stages were not "
     "separated. CURRENT COCO legacy W − K1 is a real decrease (interval below 0) although inside the G2 margin.",
     ""]
for base in ["CURRENT", "CPD"]:
    L += [f"## {base}", ""]
    for ds in ["coco", "nus", "flickr"]:
        e = f"{base}_{ds}"
        p = f"{O}/score_{e}.json"
        s = json.load(open(p))
        c = s["comparisons"]
        rb = s["rules_by_name"]
        tag = "judged" if ds != "flickr" else "report only (provisional axes)"
        L += [f"### {e} — {tag}", "", f"score_{e}.json sha256 {sha(p)[:16]}; pass {s['pass']}; n {s['n_query']} / {s['n_gallery']}", ""]
        lk, lw = rb["K1"]["label"]["legacy_mAP_at_R"], rb["W"]["label"]["legacy_mAP_at_R"]
        L += [f"- label legacy mAP@R K1 {lk:.4f} -> W {lw:.4f}; W-K1 {ci(c['W-K1']['label_legacy'])}; tie-aware W-K1 {ci(c['W-K1']['label_tie'])}",
              f"- E-K1 legacy {ci(c['E-K1']['label_legacy'])}; W-R legacy {ci(c['W-R']['label_legacy'])}",
              f"- gallery unique code ratio K1 {rb['K1']['gallery_unique_ratio']:.3f}, W {rb['W']['gallery_unique_ratio']:.3f}, E {rb['E']['gallery_unique_ratio']:.3f}, "
              f"R0/R1/R2 {rb['R0']['gallery_unique_ratio']:.3f}/{rb['R1']['gallery_unique_ratio']:.3f}/{rb['R2']['gallery_unique_ratio']:.3f}", ""]
        L += ["| axis (own slot) | W-K1 near-E1 | W-R near-E1 | W-K1 exact precision | W-K1 near precision | W-K1 exact E1 | W-K1 exact U1 | W-K1 near U1 | W-K1 own AP | W-K1 own-slot advantage |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for ax in AXES[ds]:
            pk, pr = c["W-K1"]["pairs"][ax], c["W-R"]["pairs"][ax]
            note = "" if ax in JUDGED[ds] or ds == "flickr" else " (sensitivity, not judged)"
            L.append(f"| {ax} ({s['own_axes'][ax]}){note} | {ci(pk['near']['E1'])} | {ci(pr['near']['E1'])} | {ci(pk['exact']['precision'])} | "
                     f"{ci(pk['near']['precision'])} | {ci(pk['exact']['E1'])} | {ci(pk['exact']['U1'])} | {ci(pk['near']['U1'])} | "
                     f"{ci(c['W-K1']['B_own'][ax])} | {ci(c['W-K1']['B_advantage'][ax])} |")
        m = s["mechanism"]
        for side in ["q", "g"]:
            mw = m[side]["W"]
            L.append(f"- mechanism {side}: W changed local codon fraction per slot {[round(x, 3) for x in mw['changed_fraction_per_slot']]}; "
                     f"'between' share of changed {[round(x, 3) for x in mw['between_fraction_of_changed_per_slot']]}; "
                     f"mean w1 {[round(x, 3) for x in m[side]['mean_w1_per_slot']]}; BIOG changed rows K1 {m[side]['biog_changed_row_fraction']['K1']:.3f} / W {m[side]['biog_changed_row_fraction']['W']:.3f}")
        bins = m["q"]["W_changed_by_w1_bin"]
        L.append("- q changed fraction by w1 bin: " + ", ".join(f"{b} n {v['n']} -> {('NA' if v['changed'] is None else round(v['changed'], 3))}" for b, v in bins.items()))
        L.append("")
    L += [f"### {base} verdict items (T2C_VERDICT.json)", "", "| dataset | rule | M1 | M2 | G1 | G2 | G3 | pass | n axes M1 / M2 (h) |", "|---|---|---|---|---|---|---|---|---|"]
    for ds, rec in V["bases"][base]["judged"].items():
        it = rec["items"]
        L.append(f"| {ds} | W | {it['M1']} | {it['M2']} | {it['G1']} | {it['G2']} | {it['G3']} | {rec['pass']} | {rec['n_axes_M1']} / {rec['n_axes_M2']} ({rec['h']}) |")
    for k, rec in V["report_only"][base].items():
        it = rec["items"]
        L.append(f"| {k} (report only) | {rec['rule']} | {it['M1']} | {it['M2']} | {it['G1']} | {it['G2']} | {it['G3']} | {rec['pass']} | {rec['n_axes_M1']} / {rec['n_axes_M2']} ({rec['h']}) |")
    L += ["", f"**{base} label: {V['bases'][base]['label']}**", ""]
open(OUT, "w").write("\n".join(L) + "\n")
print(OUT, sha(OUT))
