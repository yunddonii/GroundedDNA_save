"""D1-lite descriptive statistics (2026-11-05). Bucket counts only; no N x N matrix, no model. Same rows and stage inside each table.
  C = sum_b n_b (n_b - 1) / [N (N - 1)] (exact pair collision); E = sum_b (n_b / N)^2 = 1/N + (1 - 1/N) C. H2(C) = -log2 C, H2(E) = -log2 E. These are collision statistics, NOT recoverable information or Shannon total correlation.
  Independent reference = product of the observed per-slot C_m, all five slots with observed marginals, same rows. A reference, not a target: real axes are correlated."""
import collections, json, math, os, sys
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; RA = TD + "/stageRA"; O = sys.argv[1]
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, RA)
from slot_aware_projection import batch_global_first           # noqa: E402
M = json.load(open(os.path.join(O, "manifest.json")))


def stat(rows):
    c = collections.Counter(map(bytes, np.asarray(rows, np.uint8))); N = len(rows); ns = np.array(sorted(c.values(), reverse=True), float)
    pairs = ns * (ns - 1); C = float(pairs.sum() / (N * (N - 1))); E = float(((ns / N) ** 2).sum()); assert abs(E - (1 / N + (1 - 1 / N) * C)) < 1e-12
    tot = pairs.sum()
    return {"N": N, "U": len(c), "U_over_N": len(c) / N, "largest": int(ns[0]), "C": C, "E": E, "H2_C": (-math.log2(C) if C > 0 else None), "H2_E": -math.log2(E), "top1_share_of_C": float(pairs[0] / tot) if tot else None, "top10_share_of_C": float(pairs[:10].sum() / tot) if tot else None, "singleton_rows": float((ns == 1).sum() / N)}


out = {"cohort_A": {}, "cohort_B": {}}
AX = ["C_primary_object", "C_condition", "C_action", "C_scene_type"]
for ds, spec in M["cohort_A_raw_arrays"].items():
    raw = np.load(spec["path"]).astype(np.int8); assert raw.ndim == 2 and raw.shape[1] == 15
    biog = batch_global_first(raw); r = {"N": len(raw)}
    for name, code in (("RAW", raw), ("BIOG", biog)):
        sl = [code[:, 3 * m:3 * m + 3] for m in range(5)]
        per = [stat(s) for s in sl]; five, loc = stat(code), stat(code[:, 3:])
        ind5 = float(np.prod([p["C"] for p in per])); ind4 = float(np.prod([p["C"] for p in per[1:]]))
        r[name] = {"per_slot": [{k: p[k] for k in ("U", "C", "H2_C", "largest")} for p in per], "local_4": loc, "whole_5": five, "indep_ref_5": ind5, "indep_ref_4": ind4, "obs_over_indep_5": five["C"] / ind5 if ind5 else None, "obs_over_indep_4": loc["C"] / ind4 if ind4 else None,
                   "sum_H2_slots_5": float(sum(p["H2_C"] for p in per)), "sum_H2_slots_4": float(sum(p["H2_C"] for p in per[1:])), "share_of_local_equal_pairs_split_by_global": 1 - five["C"] / loc["C"] if loc["C"] else None}
    near = json.load(open(spec["near_scorer_json"])); nr = near["rows"]; p0 = []
    for a in AX:
        bd = near["per_axis"][a]["all_pairs"]["by_distance"]; p0.append(bd["0"]["n"] / sum(v["n"] for v in bd.values()))
    chk = [abs(a - b["C"]) for a, b in zip(p0, r["BIOG"]["per_slot"][1:])]
    r["identity_vs_near_scorer"] = {"near_rows": nr, "array_rows": len(raw), "same_codon_rate_max_abs_diff": float(max(chk)), "ok": bool(nr == len(raw) and max(chk) < 1e-12)}
    out["cohort_A"][ds] = r
for ds, spec in M["cohort_B_db_summaries"].items():
    c = json.load(open(spec["path"])); N = c["N"]; r = {"N": N}
    for st in ("K", "RAW", "BIOG"):
        b = c[st]; C = b["pair_collision"]; E = 1 / N + (1 - 1 / N) * C; lb = b.get("largest_bucket")
        r[st] = {"U_over_N": b["U_over_N"], "C": C, "E": E, "H2_C": -math.log2(C), "H2_E": -math.log2(E), "largest": lb, "largest_share_of_C": (lb * (lb - 1) / (N * (N - 1)) / C) if lb else None}
    r["slots_note"] = "codewords_used / codons_used only; no per-slot collision on DB"
    out["cohort_B"][ds] = r
json.dump(out, open(os.path.join(O, "d1_lite.json"), "w"), indent=1)
f = lambda v: "n/a" if v is None else (f"{v:.3f}" if abs(v) >= .01 else f"{v:.2e}")
print("COHORT A (same rows, near scorer rows)")
for ds, r in out["cohort_A"].items():
    print(f"== {ds} N={r['N']} identity vs near {r['identity_vs_near_scorer']}")
    for st in ("RAW", "BIOG"):
        x = r[st]; a, b = x["local_4"], x["whole_5"]
        print(f"  {st}: per-slot C (global first) {[f(p['C']) for p in x['per_slot']]} per-slot U {[p['U'] for p in x['per_slot']]}")
        print(f"     4-local U/N {a['U_over_N']:.3f} C {f(a['C'])} E {f(a['E'])} H2_C {a['H2_C']:.2f} H2_E {a['H2_E']:.2f} largest {a['largest']} top1 {f(a['top1_share_of_C'])} top10 {f(a['top10_share_of_C'])}")
        print(f"     5-slot  U/N {b['U_over_N']:.3f} C {f(b['C'])} E {f(b['E'])} H2_C {b['H2_C']:.2f} H2_E {b['H2_E']:.2f} largest {b['largest']} top1 {f(b['top1_share_of_C'])} top10 {f(b['top10_share_of_C'])}")
        print(f"     independent reference (observed marginals): 5-slot {x['indep_ref_5']:.2e} -> observed / reference {x['obs_over_indep_5']:.0f}x; 4-local {x['indep_ref_4']:.2e} -> {x['obs_over_indep_4']:.0f}x; sum slot H2 5 {x['sum_H2_slots_5']:.2f}, 4 {x['sum_H2_slots_4']:.2f}; local-equal pairs split by global {f(x['share_of_local_equal_pairs_split_by_global'])}")
print("COHORT B (validation DB summaries; 5-slot only)")
for ds, r in out["cohort_B"].items():
    print(f"== {ds} N={r['N']} " + " | ".join(f"{st}: U/N {r[st]['U_over_N']:.3f} C {f(r[st]['C'])} H2_C {r[st]['H2_C']:.2f} largest {r[st]['largest']} ({f(r[st]['largest_share_of_C'])} of C)" for st in ("K", "RAW", "BIOG")))
