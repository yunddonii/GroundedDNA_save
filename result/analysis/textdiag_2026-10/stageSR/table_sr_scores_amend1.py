"""Amendment 1 to the SR first-scoring tables (2026-11-25; supervision audit_SR_scoring_results_BB_smoke_clearance_20261125.txt section 3).
Read-only; the original tables (SR_SCORE_TABLE.md / .json) and the 12 result JSON stay as they are; NO rescoring.
Adds: (b) CPD s42 - CURRENT s42 paired differences with full digits; (c) A1 / L1 (COCO, >= 1 caption) and 'ambiguous' (NUS / Flickr)
sensitivity scores and intervals; graded-nDCG valid N, judged exclusion and observed-axis-count distribution per model; conditioned
selectivity per seed in both directions with both supports; (d) per-run rc / seconds / output path from the runner log.
Output: out/SR_SCORE_TABLE_AMEND1.md / .json."""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out", "score_attempt2_20261125")
LOG = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux/sr_score12_attempt2_20261125.log"
MAIN = {"coco": ["O", "O-p", "A", "L"], "nus": ["object", "scene"], "flickr": ["object", "scene"]}
AUX = {"coco": ["A1", "L1"], "nus": ["ambiguous"], "flickr": ["ambiguous"]}
SEEDS = (42, 43, 44); SLOTS = 5
NAMES = ["CPD_s42"] + [f"CURRENT_s{s}" for s in SEEDS] + [f"OFF_s{s}" for s in SEEDS]


def load(n):
    return json.load(open(os.path.join(OUT, n + ".json")))


def g(x, d=6):
    return "NA" if x is None else f"{x:+.{d}f}" if isinstance(x, float) and d == 6 else f"{x:.{d}f}"


def iv(b, d=6):
    return f"{b['diff']:+.{d}f} [{b['lo']:+.{d}f}, {b['hi']:+.{d}f}]"


def main():
    L = ["# SR first scoring — Amendment 1 (supplementary tables; original tables and JSON unchanged; no rescoring)", "",
         "Source: out/score_attempt2_20261125/*.json (12 runs) and the runner log. Intervals = paired query bootstrap (1,000, seed 0), not tests.", ""]
    J = {}
    # (d) runs
    runs = re.findall(r"\[sr-score\] (\S+) rc=(\d+) (\d+)s", open(LOG).read())
    L += ["## (d) Runs (runner log)", "", "|run|rc|seconds|output|", "|---|---|---|---|"]
    for name, rc, sec in runs:
        L.append(f"|{name}|{rc}|{sec}|out/score_attempt2_20261125/{name}.json|")
    J["runs"] = [{"name": n, "rc": int(r), "seconds": int(s)} for n, r, s in runs]
    L.append(f"\n{len(runs)} runs, all rc 0: {all(r == '0' for _, r, _ in runs)}; total {sum(int(s) for _, _, s in runs)} s.\n")
    for ds in ("coco", "nus", "flickr"):
        allr = load(f"{ds}_all_vs_CURRENT_s42"); M = allr["models"]; pair = {s: load(f"{ds}_CURRENT_vs_OFF_s{s}") for s in SEEDS}
        prov = M["CURRENT_s42"]["provisional"]; jd = J.setdefault(ds, {})
        L += [f"## {ds.upper()}" + (" (provisional axes)" if prov else ""), ""]
        # (b) CPD full digits
        b = allr["bootstrap_vs_CURRENT_s42"]["CPD_s42"]
        keys = [k for k in b if k.startswith("A/")]
        L += ["### (b) CPD s42 - CURRENT s42, every A-layer key (6 decimals; one seed, query uncertainty only)", "", "|key|diff [95 % interval]|", "|---|---|"]
        L += [f"|{k}|{iv(b[k])}|" for k in keys]
        jd["cpd_minus_current_s42"] = {k: b[k] for k in keys}
        # (c) sensitivity axes
        L += ["", "### (c) Sensitivity axes (A layer AP@R; not part of the main table)", "",
              "|model|" + "|".join(f"{a} AP (N)" for a in AUX[ds]) + "|", "|---|" + "---|" * len(AUX[ds])]
        for n in NAMES:
            L.append(f"|{n}|" + "|".join(f"{M[n]['A'][a]['ap']:.4f} ({M[n]['A'][a]['ap_n']})" for a in AUX[ds]) + "|")
        L.append("|chance|" + "|".join(f"{M['CURRENT_s42']['A'][a]['ap_chance']:.4f}" for a in AUX[ds]) + "|")
        L += ["", "|contrast|" + "|".join(AUX[ds]) + "|", "|---|" + "---|" * len(AUX[ds])]
        L.append("|CPD_s42 - CURRENT_s42|" + "|".join(iv(b[f"A/{a}/ap"], 4) for a in AUX[ds]) + "|")
        for s in SEEDS:
            bb = pair[s][f"bootstrap_vs_OFF_s{s}"][f"CURRENT_s{s}"]
            L.append(f"|CURRENT_s{s} - OFF_s{s}|" + "|".join(iv(bb[f"A/{a}/ap"], 4) for a in AUX[ds]) + "|")
        jd["sensitivity"] = {n: {a: M[n]["A"][a] for a in AUX[ds]} for n in NAMES}
        cov = M["CURRENT_s42"]["coverage"]
        L += ["", "coverage of the sensitivity axes: " + "; ".join(f"{a} {cov[a]['coverage']:.3f} (judged-pair exclusion {cov[a]['judged_exclusion_rate_mean']:.3f}, "
                                                                  f"queries without a judged gallery {cov[a]['queries_without_judged_gallery']})" for a in AUX[ds]), ""]
        # (c) graded
        gr = M["CURRENT_s42"]["A"]["graded"]; dist = gr["observed_axis_count_distribution"]; tot = sum(dist.values())
        L += ["### (c) Graded nDCG: valid N, judged exclusion, observed-axis count (gain = mean similarity of the OBSERVED axes of a pair)", "",
              f"axes used: {gr['axes']}; judged-pair exclusion {gr['judged_exclusion_rate_mean']:.4f}; observed-axis count over {tot:,} pairs: "
              + ", ".join(f"{k} axes {v:,} ({v / tot:.1%})" for k, v in sorted(dist.items())), "",
              "|model|nDCG@10 (N)|nDCG@100 (N)|nDCG@1000 (N)|", "|---|---|---|---|"]
        for n in NAMES:
            G = M[n]["A"]["graded"]
            L.append(f"|{n}|" + "|".join(f"{G[f'ndcg{k}']:.4f} ({G[f'ndcg{k}_n']})" for k in (10, 100, 1000)) + "|")
        L.append("|chance|" + "|".join(f"{gr[f'ndcg{k}_chance']:.4f}" for k in (10, 100, 1000)) + "|")
        L.append("\nThis ranks by the mean similarity of the axes observed for a pair; it is not a test of understanding the whole combination of elements.\n")
        jd["graded"] = {n: M[n]["A"]["graded"] for n in NAMES}
        # (c) selectivity
        if ds in ("nus", "flickr"):
            L += ["### (c) Conditioned selectivity per seed, both directions, both supports" + (" (provisional)" if prov else ""), "",
                  "S(a given b) = P(codon equal : a shared, b disjoint) - P(codon equal : a disjoint, b shared); supports = pair counts of the two conditions. "
                  "By this definition S(b given a) = -S(a given b) with the supports swapped: the two directions carry the same information.", "",
                  "|slot|direction|" + "|".join(NAMES) + "|", "|---|---|" + "---|" * len(NAMES)]
            jd["selectivity"] = {}
            for m in range(SLOTS):
                for c in ("selectivity(object|scene)", "selectivity(scene|object)"):
                    k = f"slot{m}/{c}"; cells = []
                    for n in NAMES:
                        x = M[n]["pairs"][k]
                        cells.append(f"{x['S']:+.5f} ({x['support_a_not_b']:,} / {x['support_b_not_a']:,})")
                    jd["selectivity"][k] = {n: M[n]["pairs"][k] for n in NAMES}
                    L.append(f"|{m}|{c[12:-1].replace('|', ' given ')}|" + "|".join(cells) + "|")
            L.append("")
    json.dump(J, open(os.path.join(HERE, "out", "SR_SCORE_TABLE_AMEND1.json"), "w"), indent=1, allow_nan=False)
    open(os.path.join(HERE, "out", "SR_SCORE_TABLE_AMEND1.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
