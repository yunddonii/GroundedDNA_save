"""(2026-12-03, CURT official stage) adapted copy of stageROT/official/rot_table.py (diff diffs/curt_table_vs_rot_table.diff), descriptive only
(nothing is selected, adopted or retried by this tool). Two SEPARATE tables, never merged:
  B  CURT_TABLE_B.json / .md  official retrieval, ONE metric: GF 15-nt codes (stageRA/slot_aware_projection.gf_batch_project_to_valid),
     nucleotide Hamming, mAP@5000 with stable database-order ties and the CalcTopMap denominator (relevant hits found in the top 5000; 0 when
     none), relevance = label Jaccard > 0, all official queries (scripts/apply_bio_projection.map_at_r via stageT/terminal_compare), plus the
     VALUE REPRODUCTION CHECK vs the 11-05/11-09 record (curt_verify.reproduction; historical comparison only). Rows: CURRENT refit repeat
     s42 / s43 / s44 at e044 (this stage), CURRENT 11-05 refit (11-09 record), CPD s42 / s43 / s44 at e044 (CPDT 11-30 record), CPD + RO s42
     at P = e044 and L = e059 (ROT 12-03 record), the 9 baselines (11-09 record, 3 seeds). Every row carries its endpoint.
  C  CURT_TABLE_C.json / .md  interpretability on the official split (curt_interp outputs): SR A layer, graded nDCG, own-slot pair precision /
     E1 / U1, caption similarity s@10 and s@10 - s_rand. Rows: CURRENT refit repeat s42 / s43 / s44 (new codes); the stored ROT reference rows
     (CPD + RO P, L; CPD s42 / s43 / s44 P) only when this stage's control re-score of CPD s42 equals the stored ROT row (interp_ok).
Input contracts are checked before any table is written. Writes exclusively."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import curt_verify as V  # noqa: E402  (paths and the value reproduction rule; no file is read at import)
OFF = V.OFF
STORED_CMP, CPDT_COMPARE, ROT_COMPARE, ROT_SR, ROT_CS = V.STORED_CMP, V.CPDT_COMPARE, V.ROT_COMPARE, V.ROT_SR, V.ROT_CS
METHODS = ("bihalf", "cibhash", "cimon", "crovca", "greedyhash", "hhch", "mls3rduh", "oh", "sdc-paper")   # stageT/terminal_compare.py METHODS
SEEDS = [42, 43, 44]
P_EP, L_EP = 44, 59
AXES = ["O", "O-p", "A", "L"]
OWN = ["slot1/O", "slot3/A", "slot4/L"]
REF_ROWS = ["RO_P", "RO_L", "CPD_s42_P", "CPD_s43_P", "CPD_s44_P"]

LIMITS_B = [
    "Descriptive only. The CURRENT refit repeat has 3 seeds; no statistical hypothesis test was run; nothing is selected, adopted or retried by this table.",
    "The value reproduction check compares this stage's official values with the stored 11-05/11-09 record as a HISTORICAL COMPARISON only: it is not a training target, not an endpoint selector and not a retry criterion. Equal values do not prove identical codes or weights. A seed whose values do not reproduce is labelled 'refit repeat, not the 11-05 model' wherever it appears.",
    "Rule (frozen 2026-12-03 before any official value): exact equality of every compared field as parsed from JSON (binary64 compared bit for bit, no tolerance); fields = the stored GF scorer run record minus the run path and the code-file identity (full.input_artifacts), and the stored terminal_compare row minus its dir, plus R / policy / canonical_rule.",
    "Endpoint e044 (= the final weights) for every CURRENT and CPD row. CPD + RO is one seed (42); its L row (e059) crosses endpoints (training-length difference) and is not an isolated RO effect.",
    "Differences are absolute mAP differences: +0.01 = +1 percentage point (pp), not +1 %.",
    "Previously exposed test comparisons: the COCO official split was read for CURRENT (11-05 / 11-09), CPD (11-30) and CPD + RO (12-03); this refit-repeat read is not a fresh held-out confirmation.",
    "CURRENT 11-05 record, CPD (CPDT 11-30), CPD + RO (ROT 12-03) and the 9 baselines (11-09) are stored records of the same function on the same official split; they are not re-scored here. The 11-05 official codes are on /data (Input/output error) and were not read.",
    "One metric only: GF 15-nt mAP@5000 with stable DB-order ties (CalcTopMap denominator), with U/N and pair collision. No legacy-raw, tie-aware SR, native-DNA or NDB value is placed in this table."]
LIMITS_C = [
    "Descriptive only; no test, no verdict, no adoption, no aggregate across axes or datasets.",
    "Part C measures how the codes associate with annotation / caption semantics. It does not show direct natural-language decoding, role binding or causal faithfulness.",
    "CURRENT rows are the refit repeat (new official codes of this stage), each labelled with its value reproduction outcome; a seed that does not reproduce is 'refit repeat, not the 11-05 model'. No 11-05 CURRENT COCO row exists: its official codes are on /data (EIO).",
    "Reference rows are the stored ROT 12-03 rows (CPD s42 / s43 / s44 at e044 from the CPDT official codes; CPD + RO s42 at P = e044 and L = e059), read from ROT's outputs without re-encoding, and shown only when this stage's control re-score of the CPD s42 codes equals the stored ROT row. CPD + RO is one seed; L crosses endpoints.",
    "CS coverage: the 1 % missingness threshold uses query + gallery rows combined as its denominator; query and gallery exclusion counts and rates are reported separately. CS covers caption-covered rows only and does not establish >= 99 % query coverage. The CS embedding is ROT's bound file (same population, captions and evaluator).",
    "The COCO official split was exposed before (CURRENT 11-05 / 11-09, CPD 11-30, CPD + RO 12-03): not a fresh held-out confirmation.",
    "SR = shared-annotation proxy (instance labels, action / place words of human captions with the opt_train dictionaries), not semantic accuracy; caption similarity = an evaluator not trained in our pipeline, object words can dominate.",
    "The label-overlap relevance of SR is not semantic equivalence. Own-slot pair measures are point values. A higher U1 is not an improvement. Baseline interpretability is unavailable (official codes unreadable, EIO)."]


def rows3(L, what, xcheck):
    """exactly one row per seed 42/43/44, status ok, 15 nt (and the scorer cross-check when the record carries it) -> {seed: row}"""
    seeds = sorted(int(r["seed"]) for r in L)
    assert seeds == SEEDS, f"{what}: seeds {seeds}"
    for r in L:
        assert r["status"] == "ok" and int(r["code_len"]) == 15, f"{what}: row {r.get('seed')} status {r.get('status')} len {r.get('code_len')}"
        assert (not xcheck) or r["crosscheck"]["ok"] is True, f"{what}: crosscheck"
    return {int(r["seed"]): r for r in L}


def contract(rec, what, kind):
    """(rot_table.contract) kind 'stored': the 11-09 record (complete, 9 fixed methods x seeds 42/43/44 once each, CURRENT ON 3 rows);
    kind 'cpd': the CPDT compare output (ours_on 3 rows, ours_off 0 rows for COCO, no baselines by design)."""
    assert int(rec["R"]) == 5000 and str(rec["policy"]).startswith("global_first"), f"{what}: R {rec.get('R')} policy {rec.get('policy')}"
    assert rec["canonical_rule"] in ("basename", "last2"), what
    on = rows3(rec["ours_on"], what + " ours_on", True)
    if kind == "stored":
        assert rec["status"] == "complete" and rec["floor"]["judged"] is True, f"{what}: status {rec.get('status')}"
        assert tuple(sorted(rec["baselines"])) == METHODS, f"{what}: methods {sorted(rec['baselines'])}"
        return on, {m: rows3(rec["baselines"][m], f"{what} {m}", False) for m in METHODS}
    assert rec["baselines"] == {} and not rec["ours_off"], f"{what}: baselines / ours_off present"
    return on, {}


def contract_ro(rec, what):
    """(rot_table.contract_ro) the ROT COCO compare: ours_on exactly [P, L] of seed 42 (e044, e059), ok, cross-checked, 15 nt."""
    assert int(rec["R"]) == 5000 and str(rec["policy"]).startswith("global_first"), f"{what}: R / policy"
    on = rec["ours_on"]
    assert len(on) == 2 and [int(r["seed"]) for r in on] == [42, 42], f"{what}: ours_on {[r.get('seed') for r in on]}"
    assert str(on[0]["dir"]).rstrip("/").endswith(f"__e{P_EP:03d}") and str(on[1]["dir"]).rstrip("/").endswith(f"__e{L_EP:03d}"), f"{what}: endpoints"
    for r in on:
        assert r["status"] == "ok" and int(r["code_len"]) == 15 and r["crosscheck"]["ok"] is True, f"{what}: row {r.get('dir')}"
    return {"P": on[0], "L": on[1]}


def contract_curt(rec, what):
    """this stage's compare: ours_on = the three refit-repeat seeds once each at e044, ok, cross-checked, 15 nt; no ours_off, no baselines."""
    assert int(rec["R"]) == 5000 and str(rec["policy"]).startswith("global_first") and rec["canonical_rule"] in ("basename", "last2"), what
    on = rows3(rec["ours_on"], what + " ours_on", True)
    assert all(V.STEM in str(r["dir"]) and str(r["dir"]).rstrip("/").endswith(f"__e{P_EP:03d}") for r in on.values()), f"{what}: dirs"
    assert rec["baselines"] == {} and not rec.get("ours_off"), f"{what}: ours_off / baselines present"
    return on


def contract_repro(rp):
    assert rp.get("complete") is True and rp["rule"] == V.RULE and sorted(int(s) for s in rp["seeds"]) == SEEDS, "value reproduction record"
    for s, v in rp["seeds"].items():
        assert v["status"] in ("REPRODUCED", "NOT REPRODUCED") and v["label"] == (V.LABEL_OK if v["status"] == "REPRODUCED" else V.LABEL_NOT), s
        assert (v["status"] == "REPRODUCED") == (v["gf_record"]["reproduced"] and v["compare_row"]["reproduced"]), s
    return {int(s): v for s, v in rp["seeds"].items()}


def ms(v):
    v = np.asarray(v, float); return float(v.mean()), float(v.std(ddof=1))


def mark(st):
    return "[R]" if st == "REPRODUCED" else "[N]"


def table_b():
    new = contract_curt(json.load(open(os.path.join(OFF, "compare", "compare_mscoco.json"))), "this stage")
    rp = contract_repro(json.load(open(os.path.join(OFF, "repro", "value_reproduction.json"))))
    cur, base = contract(json.load(open(STORED_CMP)), "stored 11-09", "stored")
    cpd, _ = contract(json.load(open(CPDT_COMPARE)), "cpdt 11-30", "cpd")
    ro = contract_ro(json.load(open(ROT_COMPARE)), "rot 12-03")
    bm = {m: ms([base[m][x]["mAP_at_R"] for x in SEEDS])[0] for m in METHODS}
    best = max(bm, key=bm.get); rank = lambda v: 1 + sum(b > v for b in bm.values())
    agg = lambda rows: {"per_seed": {x: rows[x]["mAP_at_R"] for x in SEEDS}, "mean": ms([rows[x]["mAP_at_R"] for x in SEEDS])[0],
                        "sd": ms([rows[x]["mAP_at_R"] for x in SEEDS])[1], "rank": rank(ms([rows[x]["mAP_at_R"] for x in SEEDS])[0]),
                        "U_over_N": ms([rows[x]["db_U_over_N"] for x in SEEDS])[0], "pair_collision": ms([rows[x]["db_pair_collision"] for x in SEEDS])[0],
                        "endpoint": f"e{P_EP:03d}"}
    out = {"metric": "GF 15-nt mAP@5000, stable DB-order ties, CalcTopMap denominator (hits in the top 5000), relevance label Jaccard > 0",
           "limits": LIMITS_B, "value_reproduction": {"rule": V.RULE, "n_reproduced": sum(v["status"] == "REPRODUCED" for v in rp.values()),
                                                      "seeds": {x: {"status": rp[x]["status"], "label": rp[x]["label"],
                                                                    "gf_fields": [rp[x]["gf_record"]["n_equal"], rp[x]["gf_record"]["n_fields"]],
                                                                    "compare_fields": [rp[x]["compare_row"]["n_equal"], rp[x]["compare_row"]["n_fields"]],
                                                                    "differing": [d["field"] for d in rp[x]["gf_record"]["differ"] + rp[x]["compare_row"]["differ"]],
                                                                    "missing": rp[x]["gf_record"]["missing_in_new"] + rp[x]["compare_row"]["missing_in_new"]}
                                                                for x in SEEDS}},
           "current_refit_repeat": {**agg(new), "status": {x: rp[x]["status"] for x in SEEDS}, "label": {x: rp[x]["label"] for x in SEEDS},
                                    "per_seed_U_over_N": {x: new[x]["db_U_over_N"] for x in SEEDS}, "per_seed_pair_collision": {x: new[x]["db_pair_collision"] for x in SEEDS}},
           "current_11_05_record": agg(cur), "cpd_cpdt_record": agg(cpd),
           "new_minus_record": {x: new[x]["mAP_at_R"] - cur[x]["mAP_at_R"] for x in SEEDS},
           "cpd_ro_rot_record": {e: {"endpoint": f"e{(P_EP if e == 'P' else L_EP):03d}", "seed": 42, "mAP_at_R": ro[e]["mAP_at_R"], "U_over_N": ro[e]["db_U_over_N"],
                                     "pair_collision": ro[e]["db_pair_collision"], "rank_among_9_baseline_means": rank(ro[e]["mAP_at_R"])} for e in ("P", "L")},
           "baseline_means": dict(sorted(bm.items(), key=lambda t: -t[1])), "best_baseline": best, "best_mean": bm[best]}
    md = ["# CURT official retrieval (B): CURRENT MS-COCO refit repeat, GF 15-nt mAP@5000 and value reproduction vs the 11-05/11-09 record", ""]
    md += [f"- {x}" for x in LIMITS_B] + ["", "## Value reproduction check vs the 11-05/11-09 record (historical comparison only)", "",
                                          "| seed | outcome | label | GF record fields equal / compared | compare-row fields equal / compared | differing / missing fields (first 6) |",
                                          "|---|---|---|---|---|---|"]
    for x in SEEDS:
        v = out["value_reproduction"]["seeds"][x]; dm = (v["differing"] + [f"missing:{k}" for k in v["missing"]])[:6]
        md.append(f"| {x} | {v['status']} | {v['label']} | {v['gf_fields'][0]} / {v['gf_fields'][1]} | {v['compare_fields'][0]} / {v['compare_fields'][1]} | "
                  f"{', '.join(dm) if dm else 'none'} |")
    md += ["", f"{out['value_reproduction']['n_reproduced']} of 3 seeds reproduced every compared field. Whatever the outcome: no retry, no endpoint "
               "change, every output produced. Full per-field detail: repro/value_reproduction.json.", "",
           "## MS-COCO official (query 5000, database 107218)", "",
           "| row | endpoint | s42 | s43 | s44 | mean ± SD | rank among 9 baseline means | U/N | pair collision |", "|---|---|---|---|---|---|---|---|---|"]
    r = out["current_refit_repeat"]
    md.append(f"| CURRENT refit repeat (this stage; [R] reproduced / [N] not the 11-05 model) | {r['endpoint']} | "
              + " | ".join(f"{new[x]['mAP_at_R']:.4f} {mark(rp[x]['status'])}" for x in SEEDS)
              + f" | {r['mean']:.4f} ± {r['sd']:.4f} | {r['rank']} | {r['U_over_N']:.3f} | {r['pair_collision']:.5f} |")
    for lab, y, who in (("CURRENT 11-05 refit (11-09 record)", out["current_11_05_record"], cur), ("CPD (CPDT 11-30 record)", out["cpd_cpdt_record"], cpd)):
        md.append(f"| {lab} | {y['endpoint']} | " + " | ".join(f"{who[x]['mAP_at_R']:.4f}" for x in SEEDS)
                  + f" | {y['mean']:.4f} ± {y['sd']:.4f} | {y['rank']} | {y['U_over_N']:.3f} | {y['pair_collision']:.5f} |")
    for e in ("P", "L"):
        y = out["cpd_ro_rot_record"][e]
        md.append(f"| CPD + RO {e} (ROT 12-03 record, one seed{'; crosses endpoints' if e == 'L' else ''}) | {y['endpoint']} | {y['mAP_at_R']:.4f} | — | — | "
                  f"single seed | {y['rank_among_9_baseline_means']} | {y['U_over_N']:.3f} | {y['pair_collision']:.5f} |")
    md += ["", "Per-seed difference, refit repeat − 11-09 record (absolute; pp = percentage points; exact float difference in the JSON): "
           + "; ".join(f"s{x} {d:+.6f} ({100 * d:+.4f} pp; {mark(rp[x]['status'])})" for x, d in out["new_minus_record"].items()),
           "Baselines (11-09 record, own protocol, 3-seed means): " + ", ".join(f"{m} {v:.4f}" for m, v in out["baseline_means"].items())
           + f". Best {best} {bm[best]:.4f}.", ""]
    return out, md


def fmt(x, nd=4):
    return "NA" if x is None else f"{x:.{nd}f}"


def row_of(m, c):
    row = {"A": {a: {x: m["A"][a][x] for x in ("ap", "ap_n", "ap_chance", "p10", "p100")} for a in AXES},
           "graded": {x: m["A"]["graded"][x] for x in ("ndcg10", "ndcg100", "ndcg1000", "ndcg10_chance")},
           "pairs": {p: {x: m["pairs"][p][x] for x in ("precision", "E1", "U1", "lift", "counts")} for p in OWN}}
    row["cs"] = ({"s@10": c["s@10"], "s@10-s_rand": c["s@10-s_rand"]} if c and c.get("status") == "scored"
                 else {"s@10": None, "s@10-s_rand": None, "status": "unavailable", "reason": (c or {}).get("reason")})
    return row


def md_row(name, ep, row):
    return (f"| {name} | {ep} | " + " | ".join(f"{fmt(row['A'][a]['ap'])} ({row['A'][a]['ap_n']})" for a in AXES) + " | "
            + " / ".join(fmt(row["graded"][x]) for x in ("ndcg10", "ndcg100", "ndcg1000")) + " | "
            + " | ".join(" / ".join(fmt(row["pairs"][p][x]) for x in ("precision", "E1", "U1")) for p in OWN)
            + f" | {fmt(row['cs']['s@10'])} | {fmt(row['cs']['s@10-s_rand'])} |")


def table_c():
    io = json.load(open(os.path.join(OFF, "interp_ok.json"))); assert io["pass"] is True, "interp_ok"
    sr = json.load(open(os.path.join(OFF, "interp", "sr_coco.json"))); cs = json.load(open(os.path.join(OFF, "interp", "cs_coco.json")))
    assert sr["population"]["kind"] == cs["population"]["kind"] == "official", "population"
    rp = contract_repro(json.load(open(os.path.join(OFF, "repro", "value_reproduction.json"))))
    ctl = io["reference_control"]; ref_ok = ctl.get("pass") is True
    d = {"limits": LIMITS_C, "population": sr["population"], "coverage_rows": sr["coverage_rows"], "axis_status": sr["axis_status"], "models": {},
         "reference_control": ctl, "reference_rows_shown": ref_ok,
         "unavailable": ["CURRENT 11-05 refit (official codes on /data: EIO)", "9 baselines (official codes unreadable: EIO)"]}
    nq, ng = sr["population"]["n_query"], sr["population"]["n_gallery"]
    md = ["# CURT official interpretability (C): CURRENT MS-COCO refit repeat", ""] + [f"- {x}" for x in LIMITS_C] + [""]
    md += [f"## MS-COCO (query {nq}, gallery {ng})", "", "Axis status: " + "; ".join(f"{a} = {v}" for a, v in sr["axis_status"].items()), "",
           "| model | endpoint | " + " | ".join(f"AP@R {a} (n)" for a in AXES) + " | nDCG@10 / 100 / 1000 | "
           + " | ".join(f"{p} prec / E1 / U1" for p in OWN) + " | s@10 | s@10 - s_rand |", "|" + "---|" * (2 + len(AXES) + 1 + len(OWN) + 2)]
    for x in SEEDS:
        n = f"CURRENT_s{x}"; m = sr["models"][n]; label = f"CURRENT s{x} refit repeat {mark(rp[x]['status'])}"
        if m.get("status") != "scored":
            d["models"][n] = {"status": "unavailable", "reason": m.get("reason")}; md.append(f"| {label} | e044 | unavailable: {m.get('reason')} |"); continue
        row = row_of(m, cs["models"].get(n)); row.update({"endpoint": "e044", "source": "this stage", "value_reproduction": rp[x]["status"],
                                                          "label": rp[x]["label"]})
        d["models"][n] = row; md.append(md_row(label, "e044", row))
    if ref_ok:
        rsr, rcs = json.load(open(ROT_SR)), json.load(open(ROT_CS))
        assert (rsr["population"]["n_query"], rsr["population"]["n_gallery"]) == (nq, ng), "ROT population"
        for n in REF_ROWS:
            ep = "e059" if n == "RO_L" else "e044"
            row = row_of(rsr["models"][n], rcs["models"].get(n)); row.update({"endpoint": ep, "source": "stored ROT 12-03 row (no re-encoding)"})
            d["models"]["REF_" + n] = row
            md.append(md_row({"RO_P": "CPD + RO P (ROT, one seed)", "RO_L": "CPD + RO L (ROT, one seed; crosses endpoints)"}.get(n, f"CPD {n[4:7]} (ROT row, CPDT codes)"), ep, row))
    md += ["", f"Reference control (CPD s42 codes re-scored here vs the stored ROT CPD_s42_P row): {'pass' if ref_ok else 'FAIL'} "
               f"({', '.join(f'{k} {v}' for k, v in ctl.items() if k != 'pass')}). Reference rows {'shown' if ref_ok else 'withheld'}.",
           "Seed markers: [R] value reproduction REPRODUCED; [N] NOT REPRODUCED = refit repeat, not the 11-05 model.",
           "Unavailable: " + "; ".join(d["unavailable"]), ""]
    nq0, ng0 = cs["coverage"]["query_rows_0_captions"], cs["coverage"]["gallery_rows_0_captions"]
    d["cs"] = {"coverage": cs["coverage"], "G3": cs["G3"], "established": cs["established"], "oracle": cs.get("oracle"), "emb": cs["emb"],
               "query_excluded": nq0, "query_excluded_rate": nq0 / nq, "gallery_excluded": ng0, "gallery_excluded_rate": ng0 / ng,
               "combined_excluded_rate": (nq0 + ng0) / (nq + ng)}
    o = cs.get("oracle") or {}
    md += [f"CS: G3 {cs['G3']['pass']}; rows without captions removed: query {nq0} / {nq} ({nq0 / nq:.4%}), gallery {ng0} / {ng} ({ng0 / ng:.4%}); "
           f"combined {(nq0 + ng0) / (nq + ng):.4%} vs the 1 % threshold (query + gallery denominator); established {cs['established']}. "
           f"Caption-covered rows only. Caption-oracle reference ceiling s@10 {fmt(o.get('s@10'))}, s@10 - s_rand {fmt(o.get('s@10-s_rand'))}.", ""]
    return d, md


def main():
    b, bmd = table_b(); c, cmd = table_c()     # every contract / input is checked before anything is written
    for name, obj, md in (("CURT_TABLE_B", b, bmd), ("CURT_TABLE_C", c, cmd)):
        with open(os.path.join(OFF, name + ".json"), "x") as f:
            json.dump(obj, f, indent=1)
        with open(os.path.join(OFF, name + ".md"), "x") as f:
            f.write("\n".join(md) + "\n")
    print("\n".join(bmd + [""] + cmd)); return 0


if __name__ == "__main__":
    sys.exit(main())
