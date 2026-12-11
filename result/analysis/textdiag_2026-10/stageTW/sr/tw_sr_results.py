"""TW SR results document (report only; derived from stageBI/report/bi_results.py v3). Reads the outputs run_tw_sr.sh already wrote --
nothing is re-extracted or re-scored. Shows what the inherited t2_table.py tables do not: chance AP, eligible n, P@10 and its chance, axis
coverage and judged-exclusion rate, graded nDCG, pair supports, NA, completeness; ABSOLUTE own-slot readings for BOTH arms (BU0 and BU0TW)
next to the F3 change; the BIOG 15-nt legacy retrieval (validation mAP@R, R 5000) as a separate block. TW has NO verdict and NO adoption
from these readings (PREREGISTRATION_TW.md section 3.3); the TW_TABLE_* titles "T2CT SR" and "The verdict is t2_verdict.py" are inherited
text. Usage: tw_sr_results.py <out_prefix>   (writes <out_prefix>.json and <out_prefix>.md; refuses to overwrite)"""
import glob
import hashlib
import json
import os
import re
import sys

B = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTW/sr"
BI = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBI"
O = os.path.join(B, "out")
DS = ("coco", "nus", "flickr")
EP = {"coco": (44, 59), "nus": (9, 59), "flickr": (9, 59)}
SEEDS = (42, 43, 44)
OWN = {"coco": (("O", 1), ("O-p", 1), ("A", 3), ("L", 4)), "nus": (("object", 1), ("scene", 4)), "flickr": (("object", 1), ("scene", 4))}
LOCAL = (1, 2, 3, 4)
FAM = {"F3": ("BU0TW", "BU0")}
ARMS = ("BU0", "BU0TW")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jl(p):
    return json.load(open(p))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def f4(x):
    return "NA" if x is None else f"{x:.4f}"


def score_path(fam, ds, ep, s):
    t, b = FAM[fam]
    return os.path.join(O, "score", fam, ds, f"e{ep:03d}", f"{ds}_{t}_vs_{b}_s{s}.json")


def near_path(fam, ds, ep, s):
    t, b = FAM[fam]
    return os.path.join(O, "near", fam, ds, f"e{ep:03d}", f"{ds}_{t}_vs_{b}_s{s}_near.json")


def completeness():
    c = {}
    c["runner_status"] = "rc=" + open(os.path.join(B, "run_tw_sr.rc")).read().strip()
    log = open(os.path.join(B, "run_tw_sr.log")).read()
    c["post_run_pins_rc0"] = "[twsr] post-run pins rc=0" in log
    c["caps_ok_lines"] = len(re.findall(r"\[tcx-cap\].*-> ok", log))
    streams = sorted(glob.glob(os.path.join(O, "stream_*.log")))
    c["stream_logs"] = len(streams)
    c["streams_with_DA_complete"] = sum(1 for p in streams if "D-a complete" in open(p).read())
    c["streams_with_table"] = sum(1 for p in streams if len(re.findall(r"F3 e\d+ table done", open(p).read())) == 1)
    ver = sorted(glob.glob(os.path.join(O, "verify", "*", "*", "*_verify.json")))
    vj = [jl(p) for p in ver]
    c["verify_files"] = len(vj)
    c["verify_pass"] = sum(1 for v in vj if v.get("pass") is True)
    cur = [v for v in vj if v["name"].startswith("BU0_")]
    c["bu0_bridge_entries"] = len(cur)
    c["bu0_bridge_all_arrays_equal"] = sum(1 for v in cur if v.get("report", {}).get("stored_arrays") == "all arrays equal" and v.get("pass"))
    c["score_json"] = len(glob.glob(os.path.join(O, "score", "F*", "*", "*", "*_vs_*_s4?.json")))
    nj = [jl(p) for p in glob.glob(os.path.join(O, "near", "F*", "*", "*", "*_near.json"))]
    c["near_json"] = len(nj)
    c["near_pass"] = sum(1 for n in nj if n.get("pass") is True)
    c["table_json"] = len(glob.glob(os.path.join(O, "TW_TABLE_F*_*.json")))
    c["table_md"] = len(glob.glob(os.path.join(O, "TW_TABLE_F*_*.md")))
    c["da_collision_json"] = len(glob.glob(os.path.join(O, "da", "collision_*.json")))
    c["da_usage_json"] = len(glob.glob(os.path.join(O, "da", "usage_*.json")))
    return c


def a_rec(m, ax):
    a = m["A"][ax]
    return {k: a.get(k) for k in ("ap", "ap_n", "ap_chance", "ap_chance_n", "p10", "p10_n", "p10_chance", "p100", "p100_chance")}


def own_other(m, ax, own):
    o = m["B"][f"slot{own}/{ax}"]
    others = [m["B"][f"slot{k}/{ax}"] for k in LOCAL if k != own]
    ns = {o["ap_n"]} | {x["ap_n"] for x in others}
    assert len(ns) == 1, (ax, ns)
    if o["ap"] is None or any(x["ap"] is None for x in others):
        return None
    return o["ap"] - sum(x["ap"] for x in others) / len(others)


def arm_absolute():
    """Absolute readings of BOTH arms from the F3 score JSONs; BU0's sections are cross-checked against the stageBI F2 score JSONs
    (same code by the bridge gate, same scorer and population -> expected identical)."""
    out, mism = {}, 0
    for ds in DS:
        for ep in EP[ds]:
            for arm in ARMS:
                per = []
                for s in SEEDS:
                    m1 = jl(score_path("F3", ds, ep, s))["models"][f"{arm}_s{s}"]
                    if arm == "BU0":
                        m2 = jl(os.path.join(BI, "out", "score", "F2", ds, f"e{ep:03d}", f"{ds}_BU0TKE_vs_BU0_s{s}.json"))["models"][f"BU0_s{s}"]
                        for sec in ("A", "B", "pairs", "coverage"):
                            if json.dumps(m1[sec], sort_keys=True) != json.dumps(m2[sec], sort_keys=True):
                                mism += 1
                    nr = jl(near_path("F3", ds, ep, s))["pairs"]
                    row = {"seed": s, "n_query": m1["n_query"], "n_gallery": m1["n_gallery"], "provisional": m1["provisional"], "axes": {}}
                    for ax, own in OWN[ds]:
                        b = m1["B"][f"slot{own}/{ax}"]
                        pe = nr.get(f"slot{own}/{ax}", {}).get(f"{arm}_s{s}")
                        row["axes"][ax] = {"own_slot": own, "A": a_rec(m1, ax), "B_own": {k: b.get(k) for k in ("ap", "ap_n", "ap_chance", "p10", "p10_chance")},
                                           "own_minus_other": own_other(m1, ax, own), "coverage": m1["coverage"][ax],
                                           "pairs_score": m1["pairs"][f"slot{own}/{ax}"], "exact": pe and pe["exact"], "near": pe and pe["near"]}
                    row["graded"] = m1["A"]["graded"]
                    per.append(row)
                out[f"{arm}|{ds}_e{ep:03d}"] = per
    return out, mism


def legacy():
    """BIOG 15-nt legacy retrieval (validation query vs opt_train gallery, mAP@R R 5000) from the verify records, per arm / seed."""
    out = {}
    for ds in DS:
        for ep in EP[ds]:
            for arm in ARMS:
                out[f"{arm}|{ds}_e{ep:03d}"] = [jl(os.path.join(O, "verify", ds, f"e{ep:03d}", f"{arm}_{ds}_s{s}_e{ep:03d}_verify.json"))["values"]["legacy_in_extraction"]
                                                for s in SEEDS]
    return out


def summarize_abs(absd):
    rows = []
    for key, per in absd.items():
        arm, rest = key.split("|")
        ds, ep = rest.split("_e")
        for ax, own in OWN[ds]:
            g = lambda f: [f(r["axes"][ax]) for r in per]
            rows.append({"arm": arm, "ds": ds, "ep": int(ep), "axis": ax, "own_slot": own, "provisional": per[0]["provisional"],
                         "A_ap": g(lambda a: a["A"]["ap"]), "A_ap_chance": g(lambda a: a["A"]["ap_chance"]), "A_ap_n": g(lambda a: a["A"]["ap_n"]),
                         "A_p10": g(lambda a: a["A"]["p10"]), "A_p10_chance": g(lambda a: a["A"]["p10_chance"]),
                         "B_ap": g(lambda a: a["B_own"]["ap"]), "B_ap_chance": g(lambda a: a["B_own"]["ap_chance"]), "B_ap_n": g(lambda a: a["B_own"]["ap_n"]),
                         "own_minus_other": g(lambda a: a["own_minus_other"]),
                         "coverage": g(lambda a: a["coverage"]["coverage"]), "judged_exclusion": g(lambda a: a["coverage"]["judged_exclusion_rate_mean"]),
                         "no_judged_gallery": g(lambda a: a["coverage"]["queries_without_judged_gallery"]),
                         "exact_E1": g(lambda a: a["exact"] and a["exact"]["E1"]), "exact_U1": g(lambda a: a["exact"] and a["exact"]["U1"]),
                         "exact_precision": g(lambda a: a["exact"] and a["exact"]["precision"]), "lift": g(lambda a: a["pairs_score"]["lift"]),
                         "base_rate": g(lambda a: a["pairs_score"]["base_rate"]),
                         "near_E1": g(lambda a: a["near"] and a["near"]["E1"]), "near_U1": g(lambda a: a["near"] and a["near"]["U1"]),
                         "near_precision": g(lambda a: a["near"] and a["near"]["precision"]),
                         "supports": g(lambda a: a["exact"] and a["exact"]["counts"])})
    return rows


def family_deltas():
    out = {}
    for fam, (t, b) in FAM.items():
        for ds in DS:
            for ep in EP[ds]:
                tb = jl(os.path.join(O, f"TW_TABLE_{fam}_{ds}_e{ep:03d}.json"))["rows"]
                rec = {}
                for sec in ("A", "B", "O"):
                    for k, lst in tb.get(sec, {}).items():
                        rec[f"{sec}:{k}"] = {"diff": [x["diff"] for x in lst], "mark": [x["mark"] for x in lst], "n": [x["n"] for x in lst],
                                             "na": [x["na_reason"] for x in lst]}
                for sec, lab in (("P", "exact"), ("N", "near")):
                    for k, lst in tb.get(sec, {}).items():
                        for met in ("E1", "U1", "precision"):
                            rec[f"{lab}:{k}:{met}"] = {"diff": [x[met]["diff"] for x in lst]}
                out[f"{fam}_{ds}_e{ep:03d}"] = rec
    return out


def da():
    out = {}
    for ds in DS:
        for ep in EP[ds]:
            for arm in ARMS:
                for s in SEEDS:
                    c = jl(os.path.join(O, "da", f"collision_{ds}_e{ep:03d}_{arm}_s{s}.json"))
                    u = jl(os.path.join(O, "da", f"usage_{ds}_e{ep:03d}_{arm}_s{s}.json"))
                    out[f"{ds}_e{ep:03d}_{arm}_s{s}"] = {
                        "N": c["N"], "BIOG_U_over_N": c["BIOG"]["U_over_N"], "BIOG_unrelated_pair_collision": c["BIOG"]["unrelated_pair_collision"],
                        "BIOG_unrelated_colliding_pairs": c["BIOG"]["unrelated_colliding_pairs"], "BIOG_unrelated_pairs": c["BIOG"]["unrelated_pairs"],
                        "BIOG_length": c["BIOG_length"], "BIOG_valid_fraction": c["BIOG_valid_fraction"],
                        "usage_rows": u["rows"], "usage_perplexity_mean": mean([v["perplexity"] for v in u["slots"].values()]),
                        "usage_used_min": min(v["used"] for v in u["slots"].values())}
    return out


def sgn(xs):
    return "".join("+" if x > 0 else ("−" if x < 0 else "0") for x in xs)


def summary_lines(res):
    S = []
    for arm in ARMS:
        rows = [r for r in res["abs_rows"] if r["axis"] != "O-p" and r["arm"] == arm]
        tot = 3 * len(rows)
        above = sum(1 for r in rows for i in range(3) if r["B_ap"][i] is not None and r["B_ap_chance"][i] is not None and r["B_ap"][i] > r["B_ap_chance"][i])
        oo = [(r["ds"], r["ep"], r["axis"], s) for r in rows for i, s in enumerate(SEEDS) if not (r["own_minus_other"][i] is not None and r["own_minus_other"][i] > 0)]
        S.append(f"- {arm} absolute: own-slot (B-layer) AP above its chance AP in {above}/{tot} (axis × endpoint × seed; COCO O/A/L, NUS and "
                 f"Flickr object/scene; O-p not counted); own−other > 0 in {tot - len(oo)}/{tot}" + ("; exceptions: " + ", ".join(
                     f"{d} e{e:03d} {a} s{s}" for d, e, a, s in oo) if oo else "") + ".")
    for fam, (t, b) in FAM.items():
        S.append(f"- {fam} ({t} − {b}): B-layer own-slot AP mean Δ per (dataset, endpoint, axis), marks per seed:")
        for ds in DS:
            parts = []
            for ep in EP[ds]:
                rec = res["family_deltas"][f"{fam}_{ds}_e{ep:03d}"]
                for k, v in rec.items():
                    if k.startswith("B:"):
                        parts.append(f"e{ep:03d} {k[2:]} {mean(v['diff']):+.4f} ({''.join(v['mark'])})")
            S.append(f"  - {ds}{' (provisional)' if ds == 'flickr' else ''}: " + "; ".join(parts))
        for ds in DS:
            for ep in EP[ds]:
                d = [res["da"][f"{ds}_e{ep:03d}_{t}_s{s}"]["BIOG_unrelated_pair_collision"] - res["da"][f"{ds}_e{ep:03d}_{b}_s{s}"]["BIOG_unrelated_pair_collision"] for s in SEEDS]
                lg = [x - y for x, y in zip(res["legacy"][f"{t}|{ds}_e{ep:03d}"], res["legacy"][f"{b}|{ds}_e{ep:03d}"])]
                S.append(f"- {ds} e{ep:03d}: BIOG legacy mAP@R Δ {mean(lg):+.4f} (signs {sgn(lg)}); D-a label-disjoint collision Δ "
                         f"{mean(d) * 1e4:+.3f}e-4 (signs {sgn(d)})")
    return S


def md(res):
    L = []
    c = res["completeness"]
    L += ["# Stage TW SR results — window arm BU0TW vs BU0 (validation, final BIOG 15 nt), report only",
          "",
          f"Generated {res['generated']} by stageTW/sr/tw_sr_results.py from the outputs run_tw_sr.sh already wrote (no re-extraction, no "
          "re-scoring). Validation split only: query = val, gallery = opt_train (COCO 1000/9000, NUS 1050/9450, Flickr 500/4500). Endpoints: "
          "P = COCO e044 / NUS e009 / Flickr e009, L = e059 (two epochs of the same training runs). Code = final BIOG DNA, 15 nt, nucleotide Hamming.",
          "",
          "**No verdict and no adoption from these readings.** BU0TW = final CURRENT-BU0 with ONLY the confidence-adaptive top-p window "
          "changed (COCO / Flickr (.60, .95) → (.40, .80); NUS (.40, .80) → (.30, .70)); the TR full-range flag stays off; this is not the TR "
          "arm. The TW_TABLE_* titles \"T2CT SR\" and \"The verdict is t2_verdict.py\" are inherited text from the reused t2_table.py. "
          "Interpretability direction is a hypothesis: passing the RAW guard is not a gain. Flickr is provisional (label-column names not "
          "verified): reported, not read. Datasets, seeds, P and L are never pooled.",
          "",
          "## 0. Summary (descriptive; counts computed below from the same files)",
          ""] + summary_lines(res) + [
          "",
          "## 1. Completeness",
          "",
          f"- runner: {c['runner_status']}; post-run pins rc 0: {c['post_run_pins_rc0']}; output caps ok lines: {c['caps_ok_lines']} "
          "(caps are checked after completion, not enforced while running)",
          f"- streams: {c['stream_logs']} logs, {c['streams_with_table']} with the F3 table, {c['streams_with_DA_complete']} with D-a complete",
          f"- verify: {c['verify_pass']}/{c['verify_files']} pass; BU0 bridge: {c['bu0_bridge_all_arrays_equal']}/{c['bu0_bridge_entries']} "
          "(re-extraction on this tree = the stored stageBI BU0 code, all arrays equal, as reported by the checker)",
          f"- paired score JSON: {c['score_json']}; near records: {c['near_pass']}/{c['near_json']} pass; tables: {c['table_json']} JSON + {c['table_md']} MD",
          f"- D-a: {c['da_collision_json']} collision + {c['da_usage_json']} usage records",
          f"- BU0 sections in the TW F3 score files vs the stageBI F2 score files differ in {res['bu0_cross_check_mismatches']} sections (expected 0)",
          "",
          "## 2. BIOG 15-nt legacy retrieval (validation mAP@R, R 5000; separate from the trainer RAW mAP@R of TABLE_TW and from SR)",
          "",
          "| ds | ep | BU0 s42 / s43 / s44 | BU0TW s42 / s43 / s44 | Δ per seed | signs |", "|---|---|---|---|---|---|"]
    for ds in DS:
        for ep in EP[ds]:
            b0, tw = res["legacy"][f"BU0|{ds}_e{ep:03d}"], res["legacy"][f"BU0TW|{ds}_e{ep:03d}"]
            d = [x - y for x, y in zip(tw, b0)]
            L.append(f"| {ds} | e{ep:03d} | {' / '.join(f4(x) for x in b0)} | {' / '.join(f4(x) for x in tw)} | {' / '.join(f'{x:+.4f}' for x in d)} | {sgn(d)} |")
    L += ["",
          "## 3. Absolute readings, both arms (3-seed mean shown; per seed in the JSON)",
          "",
          "Chance AP = the exact expected AP@R (R 5000) of a uniformly random ranking of each query's judged gallery (all judged items in one "
          "tie), averaged over eligible queries; not a prevalence and not a trained baseline. P@10 chance: same construction. Eligible n = "
          "queries with ≥ 1 judged relevant item. Coverage = fraction of queries with the axis observed; exclusion = mean fraction of the "
          "gallery left unjudged for a query. A layer = whole 15-nt code; B layer = own slot's 3-nt codon only. own−other = own-slot AP − mean "
          "AP of the other three local slots (same eligible queries).",
          "",
          "| arm | ds | ep | axis (own slot) | A AP / chance (n) | A P@10 / chance | B own AP / chance (n) | B own AP per seed | own−other (signs) | coverage / exclusion |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["abs_rows"]:
        prov = " (prov.)" if r["provisional"] else ""
        L.append(f"| {r['arm']} | {r['ds']}{prov} | e{r['ep']:03d} | {r['axis']} (slot{r['own_slot']}) | {f4(mean(r['A_ap']))} / {f4(mean(r['A_ap_chance']))} "
                 f"({r['A_ap_n'][0]}) | {f4(mean(r['A_p10']))} / {f4(mean(r['A_p10_chance']))} | {f4(mean(r['B_ap']))} / {f4(mean(r['B_ap_chance']))} ({r['B_ap_n'][0]}) | "
                 f"{' / '.join(f4(x) for x in r['B_ap'])} | {f4(mean(r['own_minus_other']))} ({sgn([x for x in r['own_minus_other'] if x is not None])}) | "
                 f"{f4(mean(r['coverage']))} / {f4(mean(r['judged_exclusion']))} |")
    L += ["",
          "Whole-DNA graded nDCG: per-pair relevance = mean Jaccard similarity over axes observed in both images (COCO O/A/L; NUS and Flickr "
          "object/scene). Not a per-axis score.",
          "",
          "| arm | ds | ep | nDCG@10 / chance | nDCG@100 / chance | nDCG@1000 / chance | n |",
          "|---|---|---|---|---|---|---|"]
    for key, per in res["abs"].items():
        arm, rest = key.split("|")
        ds, ep = rest.split("_e")
        g = [r["graded"] for r in per]
        L.append(f"| {arm} | {ds} | e{ep} | {f4(mean([x['ndcg10'] for x in g]))} / {f4(mean([x['ndcg10_chance'] for x in g]))} | "
                 f"{f4(mean([x['ndcg100'] for x in g]))} / {f4(mean([x['ndcg100_chance'] for x in g]))} | "
                 f"{f4(mean([x['ndcg1000'] for x in g]))} / {f4(mean([x['ndcg1000_chance'] for x in g]))} | {g[0]['ndcg10_n']} |")
    L += ["",
          "Own-slot pair metrics (exact = same own-slot codon; near = own-slot 3-nt Hamming ≤ 1). E1 = P(codon hit | the pair shares an "
          "element of the axis); U1 = P(codon hit | judged, no shared element); precision = P(shares | hit); lift = precision / base rate. "
          "A higher U1 is not an improvement. Point values from integer counts; no interval. Supports per seed in the JSON.",
          "",
          "| arm | ds | ep | axis | exact E1 / U1 / precision | lift (base rate) | near E1 / U1 / precision | s42 supports S / hits / J |",
          "|---|---|---|---|---|---|---|---|"]
    for r in res["abs_rows"]:
        sp = r["supports"][0]
        sps = f"{sp['sh']} / {sp['tp'] + sp['hu']} / {sp['j']}" if sp else "NA"
        L.append(f"| {r['arm']} | {r['ds']} | e{r['ep']:03d} | {r['axis']} | {f4(mean(r['exact_E1']))} / {f4(mean(r['exact_U1']))} / {f4(mean(r['exact_precision']))} | "
                 f"{f4(mean(r['lift']))} ({f4(mean(r['base_rate']))}) | {f4(mean(r['near_E1']))} / {f4(mean(r['near_U1']))} / {f4(mean(r['near_precision']))} | {sps} |")
    for fam, (t, b) in FAM.items():
        L += ["", f"## 4. {fam} = {t} − {b} (3-seed mean Δ; per-seed marks ▲/○/▼ from the paired query bootstrap, 1000 resamples, "
              "uncorrected, conditional on the fixed gallery and training seed)", "",
              "| ds | ep | row | mean Δ | marks | signs |", "|---|---|---|---|---|---|"]
        for ds in DS:
            for ep in EP[ds]:
                rec = res["family_deltas"][f"{fam}_{ds}_e{ep:03d}"]
                for k, v in rec.items():
                    if k.split(":")[0] in ("A", "B", "O"):
                        L.append(f"| {ds} | e{ep:03d} | {k} | {f4(mean(v['diff']))} | {''.join(v['mark'])} | {sgn([x for x in v['diff'] if x is not None])} |")
                for k, v in rec.items():
                    if k.split(":")[0] in ("exact", "near"):
                        L.append(f"| {ds} | e{ep:03d} | {k} | {f4(mean(v['diff']))} | (point) | {sgn([x for x in v['diff'] if x is not None])} |")
    L += ["", "## 5. D-a (opt_train gallery only; a separate diagnostic, different denominator from the SR pair metrics)", "",
          "Full-code (BIOG) U/N and label-disjoint pair collision over all opt_train pairs (N = 9000 / 9450 / 4500); codeword usage = the "
          "tool default, the first 1000 opt_train rows. Usage and uniqueness alone are not interpretability evidence.", "",
          "| ds | ep | arm | U/N | unrelated pair collision (×1e-4) | usage perplexity (min used) | BIOG len / valid |", "|---|---|---|---|---|---|---|"]
    for ds in DS:
        for ep in EP[ds]:
            for arm in ARMS:
                xs = [res["da"][f"{ds}_e{ep:03d}_{arm}_s{s}"] for s in SEEDS]
                L.append(f"| {ds} | e{ep:03d} | {arm} | {f4(mean([x['BIOG_U_over_N'] for x in xs]))} | "
                         f"{mean([x['BIOG_unrelated_pair_collision'] for x in xs]) * 1e4:.3f} | "
                         f"{mean([x['usage_perplexity_mean'] for x in xs]):.2f} ({min(x['usage_used_min'] for x in xs)}) | "
                         f"{xs[0]['BIOG_length']} / {min(x['BIOG_valid_fraction'] for x in xs)} |")
    L += ["", "## 6. Scope", "",
          "Observed-axis conditional results (COCO O/A/L with O-p as a sensitivity row; NUS object/scene; Flickr provisional); A = caption-word "
          "sharing (consensus ≥ 2 captions), L = place words. Not the interpretability of every image or axis, not natural-language decoding "
          "accuracy, not a text ON/OFF effect, not proof that the window is optimal. The three seeds are training repetitions; P and L reuse "
          "the same runs. No official / sealed test data. No verdict, no adoption, no change to CURRENT-BU0 from this document."]
    return "\n".join(L) + "\n"


def main():
    if len(sys.argv) != 2:
        print(__doc__); return 2
    pre = sys.argv[1]
    for ext in (".json", ".md"):
        if os.path.exists(pre + ext):
            print(f"{pre}{ext} exists; refusing to overwrite", file=sys.stderr); return 1
    absd, mism = arm_absolute()
    res = {"generated": os.popen("date '+%F %T %Z'").read().strip(), "completeness": completeness(), "abs": absd,
           "bu0_cross_check_mismatches": mism, "abs_rows": summarize_abs(absd), "legacy": legacy(), "family_deltas": family_deltas(), "da": da(),
           "tool_sha256": sha(os.path.abspath(__file__)), "manifest_sha256": sha(os.path.join(B, "tw_sr_manifest.json"))}
    with open(pre + ".json", "x") as f:
        json.dump(res, f, indent=1, allow_nan=False)
    with open(pre + ".md", "x") as f:
        f.write(md(res))
    print(f"[tw-sr-results] {pre}.json {sha(pre + '.json')}\n[tw-sr-results] {pre}.md {sha(pre + '.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
