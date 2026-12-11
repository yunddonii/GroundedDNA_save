"""FGR scorer: E1 (top-K on the original gallery, yes / no / unknown, lower / upper / coverage; expected-over-ties when the boundary
group is fully judged) and E2 (AP on the coarse-label-restricted gallery, NA unless fully judged), per model, per condition; paired
cluster bootstrap of every model vs --baseline. Usage:
  score_detail_retrieval.py --manifest M.json --annotations ANN.jsonl --out OUT.json [--baseline NAME]"""
import argparse, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fgr_core as C  # noqa: E402


def rel(p):
    return str(p).split("/images/", 1)[1] if "/images/" in str(p) else str(p)


def score(man, ann_records, baseline=None):
    spec, codes, restrict = C.load_inputs(man); conds = spec["conditions"]; K = int(spec["K"]); seed = int(spec["tie_policy"]["seed"])
    tm = spec.get("truth_mode", "visual_detail"); ann = C.validate_annotations(ann_records, conds, tm)
    res = {"K": K, "truth_mode": tm + ("" if tm == "visual_detail" else " (PROXY: caption mentions counted as truth; not a visual-detail result)"),
           "provenance_status": spec["_provenance_status"], "models": {}, "paired": {}}
    rows_by_model = {}
    for name, z in codes.items():
        q, g = z["q"], z["g"]; perm = C.tie_permutation(len(g), seed); rows = []
        for cid, cond in conds.items():
            qi = q.index(cond["query_image"]); order, dist = C.hamming_rank(z["q_dna"][qi], z["g_dna"], perm)
            a = ann.get(cid, {}); e1 = C.e1_topk(order, g, a, cond, K); ex = C.e1_expected_tie(dist, order, g, a, cond, K)
            e2 = C.ap_restricted(order, g, a, cond, restrict[cid])
            ev = {}
            for gi in order[:K]:
                for at in a.get(g[gi], {}).values():
                    ev[at["evidence_class"]] = ev.get(at["evidence_class"], 0) + 1
            rows.append({"condition_id": cid, "query_image": cond["query_image"], **{k: e1[k] for k in ("yes", "no", "unknown", "lower", "upper", "coverage")},
                         "expected_over_ties": ex, "E2_ap": e2, "E2_restricted_n": int(restrict[cid].sum()), "evidence_classes_topK": ev})
        rows_by_model[name] = rows
        res["models"][name] = {"rows": rows, "macro_lower": float(np.mean([r["lower"] for r in rows])), "macro_upper": float(np.mean([r["upper"] for r in rows])),
                               "macro_coverage": float(np.mean([r["coverage"] for r in rows])), "E2_n_defined": sum(r["E2_ap"] is not None for r in rows)}
    if baseline:
        b = rows_by_model[baseline]
        for name, rows in rows_by_model.items():
            if name == baseline:
                continue
            assert [r["condition_id"] for r in rows] == [r["condition_id"] for r in b]
            cl = [r["query_image"] for r in rows]
            res["paired"][f"{name}-{baseline}"] = {
                "lower_minus_lower (difference of the lower bounds; NOT a bound of the true difference)": C.paired_bootstrap([r["lower"] for r in rows], [r["lower"] for r in b], cl),
                "upper_minus_upper": C.paired_bootstrap([r["upper"] for r in rows], [r["upper"] for r in b], cl),
                "conservative_range_given_unknowns": {"lo (lower_A - upper_B)": float(np.mean([x["lower"] - y["upper"] for x, y in zip(rows, b)])),
                                                      "hi (upper_A - lower_B)": float(np.mean([x["upper"] - y["lower"] for x, y in zip(rows, b)]))},
                "E2_ap_diff": C.paired_bootstrap([r["E2_ap"] for r in rows], [r["E2_ap"] for r in b], cl),
                "note": "query-cluster bootstrap; it does not remove the unknown range or training-seed uncertainty"}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--annotations", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--baseline"); a = ap.parse_args()
    man = json.load(open(a.manifest)); recs = [json.loads(l) for l in open(a.annotations) if l.strip()]
    res = score(man, recs, a.baseline); json.dump(res, open(a.out, "x"), indent=1, default=str)
    with open(os.path.splitext(a.out)[0] + ".csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "condition_id", "yes", "no", "unknown", "lower", "upper", "coverage", "expected_over_ties", "E2_ap"])
        for m, d in res["models"].items():
            for r in d["rows"]:
                w.writerow([m, r["condition_id"], r["yes"], r["no"], r["unknown"], r["lower"], r["upper"], r["coverage"], r["expected_over_ties"], r["E2_ap"]])
