"""(2026-12-03, ROT official stage) copy of stageCPDT/cpdt_table.py (diff rot_table_vs_cpdt_table.diff), descriptive only (nothing is
selected by this tool). Two SEPARATE tables, never merged:
  B  ROT_TABLE_B.json / .md  official retrieval, ONE metric: GF 15-nt codes (stageRA/slot_aware_projection.gf_batch_project_to_valid),
     nucleotide Hamming, mAP@5000 with stable database-order ties and the CalcTopMap denominator (relevant hits found in the top 5000;
     0 when none), relevance = label Jaccard > 0, all official queries (scripts/apply_bio_projection.map_at_r via stageT/terminal_compare).
     Rows: CPD + RO s42 at P and at L (this stage's compare), CPD s42 / s43 / s44 at P (CPDT 11-30 record), CURRENT s42 / s43 / s44 at P
     (11-09 record), the 9 baselines (11-09 record, 3 seeds). Every row carries its endpoint.
  C  ROT_TABLE_C.json / .md  interpretability on the official split (rot_interp outputs): SR A layer (tie-aware AP@R, denominator
     min(n_relevant_judged, 5000), judged items only), graded nDCG, own-slot pair precision / E1 / U1, COCO caption similarity s@10 and
     s@10 - s_rand. Rows: CPD + RO P, L; CPD P (reference); CURRENT P (NUS / Flickr; COCO unavailable); baselines unavailable.
Input contracts are checked before any table is written (cpdt_table.contract for the stored and CPDT records; a new 'ro' contract for
this stage's compare output). Writes exclusively."""
import json, os, sys
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
OFF = os.environ.get("ROT_OFF_TEST") or os.path.join(TD, "stageROT/official/out/official")         # ROT_OFF_TEST: scratch fixtures only
STORED_DIR = os.environ.get("ROT_STORED_TEST") or os.path.join(TD, "stageT/out")                    # ROT_STORED_TEST: scratch fixtures only
CPDT_DIR = os.environ.get("ROT_CPDT_TEST") or os.path.join(TD, "stageCPDT/out/official/compare")    # ROT_CPDT_TEST: scratch fixtures only
K = [("mscoco", "coco", "COCO", 44), ("nuswide", "nus", "NUS", 9), ("flickr25k", "flickr", "Flickr", 9)]
METHODS = ("bihalf", "cibhash", "cimon", "crovca", "greedyhash", "hhch", "mls3rduh", "oh", "sdc-paper")   # stageT/terminal_compare.py METHODS
SEEDS = [42, 43, 44]
L_EP = 59
A_AXES = {"coco": ["O", "O-p", "A", "L"], "nus": ["object", "scene", "ambiguous"], "flickr": ["object", "scene", "ambiguous"]}
OWN = {"coco": ["slot1/O", "slot3/A", "slot4/L"], "nus": ["slot1/object", "slot4/scene"], "flickr": ["slot1/object", "slot4/scene"]}

LIMITS_B = [
    "Descriptive only. CPD + RO is ONE seed (42); CPD and CURRENT rows are 3 seeds; no statistical hypothesis test was run; nothing is selected or adopted by this table.",
    "Reported model = CPD + RO at L (e059), fixed before any test value from the validation verdict (stageRO/score/out/RO_VERDICT_CPDXB.md); P (COCO e044, NUS / Flickr e009) is reported separately.",
    "P and L come from the SAME seed-42 refit (two checkpoints of one run): they are never averaged or treated as seeds.",
    "The seed 43 / 44 rows of CPD and CURRENT are descriptive references; the seed-42-matched differences are shown separately.",
    "Differences are absolute mAP differences: +0.01 = +1 percentage point (pp), not +1 %.",
    "CURRENT and CPD official values exist only at P. CPD + RO at L versus CURRENT / CPD crosses endpoints: it includes a training-length difference (60 epochs vs 45 COCO / 10 NUS-Flickr) and is NOT an isolated RO effect. Only CPD + RO P vs CPD P (seed 42) shares the endpoint; the matched own-base validation comparison (stageRO) stays the intervention evidence.",
    "Previously exposed test comparisons (NUS / Flickr splits seen in development; COCO official split read for CURRENT 11-05 / 11-09 and CPD 11-30) are not a fresh held-out confirmation.",
    "Baselines and CURRENT are the stored 11-09 records and CPD the stored CPDT 11-30 record (same function, same official split); they are not re-scored together with CPD + RO (CURRENT NUS / Flickr are re-scored as a control).",
    "One metric only: GF 15-nt mAP@5000 with stable DB-order ties (CalcTopMap denominator). No legacy-raw, tie-aware SR, native-DNA or NDB value is placed in this table."]
LIMITS_C = [
    "Descriptive only; no test, no verdict, no adoption, no aggregate across axes or datasets. Flickr axes are provisional = not established; they never enter any primary aggregate.",
    "Part C measures how the codes associate with annotation / caption semantics. It does not show direct natural-language decoding, role binding or causal faithfulness.",
    "CPD + RO is one seed (42); P and L are two checkpoints of the same refit, never averaged; seed 43 / 44 reference rows are descriptive.",
    "CS coverage: the 1 % missingness threshold uses query + gallery rows combined as its denominator; query and gallery exclusion counts and rates are reported separately. CS covers caption-covered rows only and does not establish >= 99 % query coverage.",
    "Test splits were exposed before (NUS / Flickr in development; COCO official read for CURRENT and CPD): not a fresh held-out confirmation.",
    "SR = shared-annotation proxy (COCO: instance labels, action / place words of human captions with the opt_train dictionaries; NUS / Flickr: label groups), not semantic accuracy; caption similarity = an evaluator not trained in our pipeline, object words can dominate.",
    "The label-overlap relevance of SR is not semantic equivalence. Own-slot pair measures are point values. A higher U1 is not an improvement.",
    "Reference rows: CPD (CPDT official codes) and CURRENT NUS / Flickr (stored official codes) at P. CURRENT COCO official codes are on /data (Input/output error): unavailable. Baseline official codes are unreadable (EIO): no baseline row.",
    "CPD + RO at L vs CPD / CURRENT at P crosses endpoints (training-length difference), not an isolated RO effect."]


def rows3(L, what, xcheck):
    """exactly one row per seed 42/43/44, status ok, 15 nt (and the scorer cross-check when the record carries it) -> {seed: row}"""
    seeds = sorted(int(r["seed"]) for r in L)
    assert seeds == SEEDS, f"{what}: seeds {seeds}"
    for r in L:
        assert r["status"] == "ok" and int(r["code_len"]) == 15, f"{what}: row {r.get('seed')} status {r.get('status')} len {r.get('code_len')}"
        assert (not xcheck) or r["crosscheck"]["ok"] is True, f"{what}: crosscheck"
    return {int(r["seed"]): r for r in L}


def contract(rec, what, kind):
    """kind 'stored': the 11-09 record (complete, 9 fixed methods x seeds 42/43/44 once each, CURRENT ON 3 rows);
    kind 'cpd': the CPDT compare output (ours_on 3 rows, ours_off 0 or 3 rows, no baselines by design)."""
    assert int(rec["R"]) == 5000 and str(rec["policy"]).startswith("global_first"), f"{what}: R {rec.get('R')} policy {rec.get('policy')}"
    assert rec["canonical_rule"] in ("basename", "last2"), what
    on = rows3(rec["ours_on"], what + " ours_on", True)
    if kind == "stored":
        assert rec["status"] == "complete" and rec["floor"]["judged"] is True, f"{what}: status {rec.get('status')}"
        assert tuple(sorted(rec["baselines"])) == METHODS, f"{what}: methods {sorted(rec['baselines'])}"
        base = {m: rows3(rec["baselines"][m], f"{what} {m}", False) for m in METHODS}
        return on, base
    assert rec["baselines"] == {}, f"{what}: baselines present"
    off = rows3(rec["ours_off"], what + " ours_off", True) if rec["ours_off"] else {}
    return on, off


def contract_ro(rec, what, P):
    """this stage's compare output: ours_on exactly [P, L] of seed 42 (order, endpoint names), ok, cross-checked, 15 nt; ours_off 0 or 3."""
    assert int(rec["R"]) == 5000 and str(rec["policy"]).startswith("global_first"), f"{what}: R / policy"
    assert rec["canonical_rule"] in ("basename", "last2"), what
    on = rec["ours_on"]
    assert len(on) == 2 and [int(r["seed"]) for r in on] == [42, 42], f"{what}: ours_on {[r.get('seed') for r in on]}"
    assert str(on[0]["dir"]).rstrip("/").endswith(f"__e{P:03d}") and str(on[1]["dir"]).rstrip("/").endswith(f"__e{L_EP:03d}"), f"{what}: endpoints"
    for r in on:
        assert r["status"] == "ok" and int(r["code_len"]) == 15 and r["crosscheck"]["ok"] is True, f"{what}: row {r.get('dir')}"
    assert rec["baselines"] == {}, f"{what}: baselines present"
    off = rows3(rec["ours_off"], what + " ours_off", True) if rec["ours_off"] else {}
    return {"P": on[0], "L": on[1]}, off


def ms(v):
    v = np.asarray(v, float); return float(v.mean()), float(v.std(ddof=1))


def table_b():
    out = {"metric": "GF 15-nt mAP@5000, stable DB-order ties, CalcTopMap denominator (hits in the top 5000), relevance label Jaccard > 0",
           "limits": LIMITS_B, "datasets": {}}
    md = ["# ROT official retrieval (B): CPD + RO vs CPD vs CURRENT vs 9 baselines", ""] + [f"- {x}" for x in LIMITS_B] + [""]
    for k, s, nm, P in K:
        c = json.load(open(os.path.join(OFF, "compare", f"compare_{k}.json")))
        st = json.load(open(os.path.join(STORED_DIR, f"terminal_compare_{s}.json")))
        cp = json.load(open(os.path.join(CPDT_DIR, f"compare_{k}.json")))
        cur, base = contract(st, f"stored {k}", "stored"); cpd, cpd_off = contract(cp, f"cpdt {k}", "cpd"); ro, off = contract_ro(c, f"ro {k}", P)
        assert (k == "mscoco") == (not off) and (k == "mscoco") == (not cpd_off), f"{k}: ours_off rows"
        for x, r in off.items():   # NUS / Flickr: CURRENT re-scored here must equal the stored record (mAP and U/N)
            assert abs(r["mAP_at_R"] - cur[x]["mAP_at_R"]) <= 1e-6 and abs(r["db_U_over_N"] - cur[x]["db_U_over_N"]) <= 1e-9, (k, x)
        bm = {m: ms([base[m][x]["mAP_at_R"] for x in SEEDS])[0] for m in METHODS}
        best = max(bm, key=bm.get); rank = lambda v: 1 + sum(b > v for b in bm.values())
        cm, cs = ms([cpd[x]["mAP_at_R"] for x in SEEDS]); um, us = ms([cur[x]["mAP_at_R"] for x in SEEDS])
        r = {"ro": {e: {"endpoint": f"e{(P if e == 'P' else L_EP):03d}", "seed": 42, "mAP_at_R": ro[e]["mAP_at_R"], "U_over_N": ro[e]["db_U_over_N"],
                        "pair_collision": ro[e]["db_pair_collision"], "rank_among_9_baseline_means": rank(ro[e]["mAP_at_R"])} for e in ("P", "L")},
             "cpd": {"endpoint": f"e{P:03d}", "per_seed": {x: cpd[x]["mAP_at_R"] for x in SEEDS}, "mean": cm, "sd": cs, "rank": rank(cm),
                     "U_over_N": ms([cpd[x]["db_U_over_N"] for x in SEEDS])[0], "pair_collision": ms([cpd[x]["db_pair_collision"] for x in SEEDS])[0]},
             "current": {"endpoint": f"e{P:03d}", "per_seed": {x: cur[x]["mAP_at_R"] for x in SEEDS}, "mean": um, "sd": us, "rank": rank(um),
                         "U_over_N": ms([cur[x]["db_U_over_N"] for x in SEEDS])[0], "pair_collision": ms([cur[x]["db_pair_collision"] for x in SEEDS])[0]},
             "baseline_means": dict(sorted(bm.items(), key=lambda t: -t[1])), "best_baseline": best, "best_mean": bm[best],
             "differences_seed42": {"RO_P - CPD_P (same endpoint)": ro["P"]["mAP_at_R"] - cpd[42]["mAP_at_R"],
                                    "RO_L - CPD_P (crosses endpoints; training-length difference)": ro["L"]["mAP_at_R"] - cpd[42]["mAP_at_R"],
                                    "RO_P - CURRENT_P (same endpoint; CPD and RO differ from CURRENT)": ro["P"]["mAP_at_R"] - cur[42]["mAP_at_R"],
                                    "RO_L - CURRENT_P (crosses endpoints; training-length difference)": ro["L"]["mAP_at_R"] - cur[42]["mAP_at_R"]}}
        out["datasets"][k] = r
        md += [f"## {nm}", "", "| row | endpoint | s42 | s43 | s44 | mean ± SD | rank among 9 baseline means | U/N | pair collision |",
               "|---|---|---|---|---|---|---|---|---|"]
        for e in ("P", "L"):
            x = r["ro"][e]
            md.append(f"| CPD + RO ({'reported model' if e == 'L' else 'also reported'}) | {e} = {x['endpoint']} | {x['mAP_at_R']:.4f} | — | — | single seed | "
                      f"{x['rank_among_9_baseline_means']} | {x['U_over_N']:.3f} | {x['pair_collision']:.5f} |")
        for lab, y, who in (("CPD (CPDT 11-30 record)", r["cpd"], cpd), ("CURRENT (11-09 record)", r["current"], cur)):
            md.append(f"| {lab} | P = {y['endpoint']} | " + " | ".join(f"{who[x]['mAP_at_R']:.4f}" for x in SEEDS) +
                      f" | {y['mean']:.4f} ± {y['sd']:.4f} | {y['rank']} | {y['U_over_N']:.3f} | {y['pair_collision']:.5f} |")
        md += ["", "Seed-42-matched differences (absolute; pp = percentage points): " + "; ".join(f"{a} {b:+.4f} ({100 * b:+.2f} pp)" for a, b in r["differences_seed42"].items()),
               f"Baselines (11-09 record, own protocol, 3-seed means): " + ", ".join(f"{m} {v:.4f}" for m, v in r["baseline_means"].items())
               + f". Best {best} {bm[best]:.4f}.", ""]
    return out, md


def fmt(x, nd=4):
    return "NA" if x is None else f"{x:.{nd}f}"


def table_c():
    out = {"limits": LIMITS_C, "datasets": {}}
    md = ["# ROT official interpretability (C)", ""] + [f"- {x}" for x in LIMITS_C] + [""]
    for k, s, nm, P in K:
        sr = json.load(open(os.path.join(OFF, "interp", f"sr_{s}.json")))
        assert sr["population"]["kind"] == "official", k
        cs = json.load(open(os.path.join(OFF, "interp", "cs_coco.json"))) if s == "coco" else None
        d = {"population": sr["population"], "coverage_rows": sr["coverage_rows"], "axis_status": sr["axis_status"], "models": {},
             "unavailable": ["CURRENT (official codes on /data: EIO)"] * (s == "coco") + ["9 baselines (official codes unreadable: EIO)"]}
        md += [f"## {nm} (query {sr['population']['n_query']}, gallery {sr['population']['n_gallery']})", "",
               "Axis status: " + "; ".join(f"{a} = {v}" for a, v in sr["axis_status"].items()), "",
               "| model | endpoint | " + " | ".join(f"AP@R {a} (n)" for a in A_AXES[s]) + " | nDCG@10 / 100 / 1000 | "
               + " | ".join(f"{p} prec / E1 / U1" for p in OWN[s]) + (" | s@10 | s@10 - s_rand |" if cs else " |"),
               "|" + "---|" * (2 + len(A_AXES[s]) + 1 + len(OWN[s]) + (2 if cs else 0))]
        for mname, m in sr["models"].items():
            ep = mname.split("_")[-1]
            if m.get("status") != "scored":
                d["models"][mname] = {"endpoint": ep, "status": "unavailable", "reason": m.get("reason")}
                md.append(f"| {mname} | {ep} | unavailable: {m.get('reason')} |"); continue
            row = {"endpoint": ep, "A": {a: {x: m["A"][a][x] for x in ("ap", "ap_n", "ap_chance", "p10", "p100")} for a in A_AXES[s]},
                   "graded": {x: m["A"]["graded"][x] for x in ("ndcg10", "ndcg100", "ndcg1000", "ndcg10_chance")},
                   "pairs": {p: {x: m["pairs"][p][x] for x in ("precision", "E1", "U1", "lift", "counts")} for p in OWN[s]}}
            if cs:
                c = cs["models"][mname]
                row["cs"] = ({"s@10": c["s@10"], "s@10-s_rand": c["s@10-s_rand"], "established": cs["established"]} if c.get("status") == "scored"
                             else {"s@10": None, "s@10-s_rand": None, "status": "unavailable", "reason": c.get("reason")})
            d["models"][mname] = row
            md.append(f"| {mname} | {ep} | " + " | ".join(f"{fmt(row['A'][a]['ap'])} ({row['A'][a]['ap_n']})" for a in A_AXES[s]) + " | "
                      + " / ".join(fmt(row["graded"][x]) for x in ("ndcg10", "ndcg100", "ndcg1000")) + " | "
                      + " | ".join(" / ".join(fmt(row["pairs"][p][x]) for x in ("precision", "E1", "U1")) for p in OWN[s])
                      + (f" | {fmt(row['cs']['s@10'])} | {fmt(row['cs']['s@10-s_rand'])} |" if cs else " |"))
        md += ["", "Unavailable: " + "; ".join(d["unavailable"]), ""]
        if cs:
            nq0, ng0 = cs["coverage"]["query_rows_0_captions"], cs["coverage"]["gallery_rows_0_captions"]
            nq, ng = sr["population"]["n_query"], sr["population"]["n_gallery"]
            d["cs"] = {"coverage": cs["coverage"], "G3": cs["G3"], "established": cs["established"], "oracle": cs.get("oracle"),
                       "query_excluded": nq0, "query_excluded_rate": nq0 / nq, "gallery_excluded": ng0, "gallery_excluded_rate": ng0 / ng,
                       "combined_excluded_rate": (nq0 + ng0) / (nq + ng)}
            md += [f"CS: G3 {cs['G3']['pass']}; rows without captions removed: query {nq0} / {nq} ({nq0 / nq:.4%}), gallery {ng0} / {ng} "
                   f"({ng0 / ng:.4%}); combined {(nq0 + ng0) / (nq + ng):.4%} vs the 1 % threshold (query + gallery denominator); "
                   f"established {cs['established']}. Caption-covered rows only.", ""]
        out["datasets"][k] = d
    return out, md


def main():
    b, bmd = table_b(); c, cmd = table_c()     # both contracts / inputs are checked before anything is written
    for name, obj, md in (("ROT_TABLE_B", b, bmd), ("ROT_TABLE_C", c, cmd)):
        with open(os.path.join(OFF, name + ".json"), "x") as f:
            json.dump(obj, f, indent=1)
        with open(os.path.join(OFF, name + ".md"), "x") as f:
            f.write("\n".join(md) + "\n")
    print("\n".join(bmd + [""] + cmd)); return 0


if __name__ == "__main__":
    sys.exit(main())
