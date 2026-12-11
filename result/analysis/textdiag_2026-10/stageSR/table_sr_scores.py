"""Read-only tables of the SR first scoring (2026-11-25; contract v2.1; audit 06:33 section 3 reporting rules).
Input: out/score_attempt2_20261125/*.json (12 runs). Output: out/SR_SCORE_TABLE.md / .json. No scoring is redone here.
Reported with every value: valid N, chance, coverage / judged exclusion / queries without a judged gallery, pair support.
Paired query-bootstrap differences (1,000 resamples, seed 0, from sr_score.py) are intervals, not tests.
Rules: SR AP@R is not comparable with legacy mAP@R; COCO action-word sharing is not relation retrieval; Flickr axes are provisional
(no contribution gate); the CPD s42 bootstrap is over queries (not seed reproducibility); text-OFF runs are a different recipe
(not a single-flag contrast)."""
import json, math, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out", "score_attempt2_20261125")
AXES = {"coco": ["O", "O-p", "A", "L"], "nus": ["object", "scene"], "flickr": ["object", "scene"]}
AUX = {"coco": ["A1", "L1"], "nus": ["ambiguous"], "flickr": ["ambiguous"]}
SEEDS = (42, 43, 44); SLOTS = 5


def load(name):
    return json.load(open(os.path.join(OUT, name + ".json")))


def f(x, d=3):
    return "NA" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def ms(v):
    v = [x for x in v if x is not None]
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) if v else (None, None)


def main():
    J = {"datasets": {}}; L = ["# SR first scoring (validation query x opt_train gallery; BIOG final DNA, plain view)", "",
                               "Not a significance test. Intervals = paired query bootstrap (1,000, seed 0). " + __doc__.split("Rules: ")[1].replace("\n", " "), ""]
    for ds in ("coco", "nus", "flickr"):
        allr = load(f"{ds}_all_vs_CURRENT_s42"); M = allr["models"]; prov = M["CURRENT_s42"]["provisional"]
        pair = {s: load(f"{ds}_CURRENT_vs_OFF_s{s}") for s in SEEDS}
        axes = AXES[ds]; jd = {"provisional": prov, "n_query": M["CURRENT_s42"]["n_query"], "n_gallery": M["CURRENT_s42"]["n_gallery"]}
        L += [f"## {ds.upper()}" + (" (PROVISIONAL axes: report only, no contribution gate)" if prov else ""),
              f"query {jd['n_query']} / gallery {jd['n_gallery']}", ""]
        cov = M["CURRENT_s42"]["coverage"]
        L += ["coverage (annotation-only, identical for every model): axis | coverage | judged-pair exclusion | queries without a judged gallery",
              "|axis|coverage|judged excl.|queries w/o judged|", "|---|---|---|---|"]
        for a in axes + AUX[ds]:
            c = cov[a]; L.append(f"|{a}|{f(c['coverage'])}|{f(c['judged_exclusion_rate_mean'])}|{c['queries_without_judged_gallery']}|")
        jd["coverage"] = cov
        # A layer
        L += ["", "### A layer (full 15-nt DNA Hamming): binary AP@R per axis, graded nDCG", "",
              "|model|" + "|".join(f"{a} AP (N)" for a in axes) + "|nDCG@10|nDCG@100|nDCG@1000|", "|---|" + "---|" * (len(axes) + 3)]
        chance = M["CURRENT_s42"]["A"]; g = chance["graded"]
        names = ["CPD_s42"] + [f"CURRENT_s{s}" for s in SEEDS] + [f"OFF_s{s}" for s in SEEDS]
        jd["A"] = {}
        for n in names:
            A = M[n]["A"]; jd["A"][n] = {a: A[a] for a in axes + AUX[ds] + ["graded"]}
            L.append(f"|{n}|" + "|".join(f"{f(A[a]['ap'])} ({A[a]['ap_n']})" for a in axes) +
                     f"|{f(A['graded']['ndcg10'])}|{f(A['graded']['ndcg100'])}|{f(A['graded']['ndcg1000'])}|")
        L.append("|chance|" + "|".join(f(chance[a]["ap_chance"]) for a in axes) + f"|{f(g['ndcg10_chance'])}|{f(g['ndcg100_chance'])}|{f(g['ndcg1000_chance'])}|")
        for lab, grp in (("CURRENT mean (SD, 3 seeds)", [f"CURRENT_s{s}" for s in SEEDS]), ("OFF mean (SD, 3 seeds)", [f"OFF_s{s}" for s in SEEDS])):
            row = []
            for a in axes:
                m_, s_ = ms([M[n]["A"][a]["ap"] for n in grp]); row.append(f"{f(m_)} ({f(s_)})")
            for k in ("ndcg10", "ndcg100", "ndcg1000"):
                m_, s_ = ms([M[n]["A"]["graded"][k] for n in grp]); row.append(f"{f(m_)} ({f(s_)})")
            L.append(f"|{lab}|" + "|".join(row) + "|")
        # paired differences, A layer
        keys = [f"A/{a}/ap" for a in axes] + [f"A/graded/ndcg{k}" for k in (10, 100, 1000)]
        L += ["", "Paired differences (query bootstrap 95% interval):", "",
              "|contrast|" + "|".join(k.split("/", 1)[1] for k in keys) + "|", "|---|" + "---|" * len(keys)]
        jd["paired_A"] = {}
        b = allr["bootstrap_vs_CURRENT_s42"]["CPD_s42"]
        L.append("|CPD_s42 - CURRENT_s42|" + "|".join(f"{f(b[k]['diff'])} [{f(b[k]['lo'])}, {f(b[k]['hi'])}]" for k in keys) + "|")
        jd["paired_A"]["CPD_s42-CURRENT_s42"] = {k: b[k] for k in keys}
        for s in SEEDS:
            bb = pair[s][f"bootstrap_vs_OFF_s{s}"][f"CURRENT_s{s}"]
            L.append(f"|CURRENT_s{s} - OFF_s{s}|" + "|".join(f"{f(bb[k]['diff'])} [{f(bb[k]['lo'])}, {f(bb[k]['hi'])}]" for k in keys) + "|")
            jd["paired_A"][f"CURRENT_s{s}-OFF_s{s}"] = {k: bb[k] for k in keys}
        L.append("|CURRENT - OFF: seeds with interval > 0 / < 0|" + "|".join(
            f"{sum(pair[s][f'bootstrap_vs_OFF_s{s}'][f'CURRENT_s{s}'][k]['lo'] > 0 for s in SEEDS)} / "
            f"{sum(pair[s][f'bootstrap_vs_OFF_s{s}'][f'CURRENT_s{s}'][k]['hi'] < 0 for s in SEEDS)}" for k in keys) + "|")
        # B layer
        L += ["", "### B layer (one slot's codon only, no tie-break): AP@R slot x axis. Compare slots WITHIN a column; compare with OFF in the same cell.", ""]
        jd["B"] = {}
        for lab, grp in (("CPD_s42", ["CPD_s42"]), ("CURRENT (mean of 3 seeds)", [f"CURRENT_s{s}" for s in SEEDS]),
                         ("OFF (mean of 3 seeds)", [f"OFF_s{s}" for s in SEEDS])):
            L += [f"{lab}:", "", "|slot|" + "|".join(axes) + "|", "|---|" + "---|" * len(axes)]
            for m in range(SLOTS):
                L.append(f"|{m}|" + "|".join(f(ms([M[n]['B'][f'slot{m}/{a}']['ap'] for n in grp])[0]) for a in axes) + "|")
            L.append("|chance|" + "|".join(f(M["CURRENT_s42"]["B"][f"slot0/{a}"]["ap_chance"]) for a in axes) + "|")
            L.append("")
            jd["B"][lab] = {f"slot{m}/{a}": ms([M[n]["B"][f"slot{m}/{a}"]["ap"] for n in grp]) for m in range(SLOTS) for a in axes}
        L += ["CURRENT_s - OFF_s per cell: mean difference over 3 seeds; seeds whose interval is > 0 / < 0:", "",
              "|slot|" + "|".join(axes) + "|", "|---|" + "---|" * len(axes)]
        jd["paired_B"] = {}
        for m in range(SLOTS):
            row = []
            for a in axes:
                k = f"B/slot{m}/{a}/ap"; bs = [pair[s][f"bootstrap_vs_OFF_s{s}"][f"CURRENT_s{s}"][k] for s in SEEDS]
                row.append(f"{f(st.mean(x['diff'] for x in bs))} ({sum(x['lo'] > 0 for x in bs)}/{sum(x['hi'] < 0 for x in bs)})")
                jd["paired_B"][k] = bs
            L.append(f"|{m}|" + "|".join(row) + "|")
        # pair sharing
        L += ["", "### Pair sharing (slot codon equal vs axis element shared), judged validation x opt_train pairs", "",
              "|slot / axis|CURRENT precision|OFF precision|base rate|CURRENT lift|OFF lift|CURRENT recall|OFF recall|precision support (CURRENT s42)|",
              "|---|---|---|---|---|---|---|---|---|"]
        jd["pairs"] = {}
        for m in range(SLOTS):
            for a in axes:
                k = f"slot{m}/{a}"
                cur = [M[f"CURRENT_s{s}"]["pairs"][k] for s in SEEDS]; off = [M[f"OFF_s{s}"]["pairs"][k] for s in SEEDS]
                mv = lambda lst, q: ms([x[q] for x in lst])[0]  # noqa: E731
                L.append(f"|{k}|{f(mv(cur, 'precision'))}|{f(mv(off, 'precision'))}|{f(cur[0]['base_rate'])}|{f(mv(cur, 'lift'), 2)}|{f(mv(off, 'lift'), 2)}|"
                         f"{f(mv(cur, 'recall'))}|{f(mv(off, 'recall'))}|{cur[0]['precision_support']}|")
                jd["pairs"][k] = {"CURRENT": cur, "OFF": off, "CPD_s42": M["CPD_s42"]["pairs"][k]}
        if ds in ("nus", "flickr"):
            L += ["", "Conditioned selectivity S_m(a|b) = P(codon equal | a shared, b disjoint) - P(codon equal | a disjoint, b shared)"
                  + (" (PROVISIONAL)" if prov else ""), "", "|slot|S(object|scene) CURRENT|OFF|S(scene|object) CURRENT|OFF|", "|---|---|---|---|---|"]
            jd["selectivity"] = {}
            for m in range(SLOTS):
                vals = []
                for c in ("selectivity(object|scene)", "selectivity(scene|object)"):
                    k = f"slot{m}/{c}"
                    cur = [M[f"CURRENT_s{s}"]["pairs"][k] for s in SEEDS]; off = [M[f"OFF_s{s}"]["pairs"][k] for s in SEEDS]
                    key = next(x for x in ("selectivity", "S", "value") if x in cur[0])
                    vals += [f(ms([x[key] for x in cur])[0]), f(ms([x[key] for x in off])[0])]
                    jd["selectivity"][k] = {"CURRENT": cur, "OFF": off}
                L.append(f"|{m}|" + "|".join(vals) + "|")
        L.append("")
        J["datasets"][ds] = jd
    json.dump(J, open(os.path.join(HERE, "out", "SR_SCORE_TABLE.json"), "w"), indent=1, allow_nan=False, default=str)
    open(os.path.join(HERE, "out", "SR_SCORE_TABLE.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
