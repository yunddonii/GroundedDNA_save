"""Addendum RCP-R0 summary (2026-11-02; prereg stageV6 'Addendum RCP-R0'). Gate, fixed before any number: per dataset, seed means over 42-44,
on EACH local slot the half-B agreement with the fixed teacher target k_T0(B) is strictly higher under RC-P than under CURRENT, AND
val mAP@R (global-first DNA, DB = half B) RC-P - CURRENT >= -.008; on 3 / 3 datasets -> R0 PASS (mechanism pre-check only). Any missing /
non-finite gate input, a missing seed, a failed identity control, a wrong routing mode or zero patch calls -> INCOMPLETE / HOLD (no gate reading).
RC-D fitted on the same half A and the other readings are reported without a gate. Writes SUMMARY_RCP_R0.md + summary_rcp_r0.json."""
import argparse, json, math, os
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__))
DS = ("coco", "nus", "flickr25k"); SEEDS = (42, 43, 44); SL = ("1", "2", "3", "4")
NAME = {"coco": "COCO T10W15 N44", "nus": "NUS base N9", "flickr25k": "Flickr base N9"}
fin = lambda v: v is not None and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
jl = lambda p: json.load(open(p)) if os.path.exists(p) else None


def g(x, *ks):
    for k in ks:
        if not isinstance(x, dict) or k not in x:
            return None
        x = x[k]
    return x


def core_ok(o):
    if not o or o.get("identity") is not False or not (o.get("patched_quantizer_calls") or 0) > 0:
        return False
    rm = o.get("routing_modes") or {}
    if rm.get("Tp") != ["text"] or not rm.get("D") or "text" in rm["D"]:
        return False
    vals = [g(o, "slots", m, "agreement_B", k) for m in SL for k in ("CURRENT", "RCP")]
    vals += [g(o, "retrieval_BIOG", k, "mAP_DB_half_B") for k in ("CURRENT", "RCP")]
    return all(fin(v) for v in vals)


REPORT = ([("retrieval_BIOG", v, k) for v in ("CURRENT", "RCP", "RCD_A_ref") for k in ("half_B_U_over_N", "half_B_pair_collision")]
          + [("retrieval_BIOG", "RCD_A_ref", "mAP_DB_half_B")] + [("map_at_r", k) for k in ("DB_half_B", "configured_R", "effective_R_half_B")]
          + [("slots", m, "agreement_B", "RCD_A_ref") for m in SL] + [("slots", m, "teacher_support_A", c) for m in SL for c in ("cells_0", "cells_1", "cells_lt5")]
          + [("slots", m, "codon", k) for m in SL for k in ("codewords_codon_changed", "used_codewords_B_CURRENT", "used_codewords_B_RCP",
                                                              "codewords_per_codon_B_CURRENT", "codewords_per_codon_B_RCP")])


def report_missing(O):
    """Required report values (no gate): every listed field finite in every seed, and one non-empty half-B id hash shared by the seeds."""
    miss = [f"s{s}:" + "/".join(map(str, p)) for s, o in zip(SEEDS, O) for p in REPORT if not fin(g(o, *p))]
    ids = [g(o, "ids", "B") for o in O]
    if not all(isinstance(x, str) and x for x in ids) or len(set(ids)) != 1:
        miss.append("ids/B (missing or differs across seeds)")
    return miss


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in_dir", default=os.path.join(RA, "rcp", "out")); ap.add_argument("--id_dir", default=os.path.join(RA, "rcp", "id"))
    ap.add_argument("--out_md", default=os.path.join(RA, "SUMMARY_RCP_R0.md")); ap.add_argument("--out_json", default=os.path.join(RA, "summary_rcp_r0.json"))
    ap.add_argument("--ref_root", default=RA); a = ap.parse_args()
    REF = {"coco": "postbio/mideval_lam/mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s42__e044_BIOG.json",
           "nus": "postbio/mideval/nus_base_s42_BIOG.json", "flickr25k": "postbio/mideval/flickr25k_base_s42_BIOG.json"}
    f3 = lambda v: f"{v:.3f}"; f4 = lambda v: f"{v:.4f}"
    L = ["# Addendum RCP-R0 — teacher-membership deployment recentring, fit on opt_train half A, measured on half B (global-first DNA, validation)", "",
         "RC-P: new local centre k = mean of deployment tokens (eval, no captions, plain view) of half-A rows whose caption-routed index on the original",
         "codebook C0 is k; empty cell keeps C0. Target on half B = the caption-routed index on C0 (fixed). RC-D ref = the same step with the deployment",
         "tokens' own C0 index. Half-B captions build only the fixed target. Not an independent generalisation test (the model trained on A and B).",
         "INCOMPLETE = a gate input missing / non-finite or a control failed (no gate reading); HOLD = gate inputs complete but a required report value",
         "missing / non-finite (no verdict). Seed means 42-44; descriptive, no test.", ""]
    # identity controls (precondition)
    idres = {}
    for ds in DS:
        o = jl(os.path.join(a.id_dir, f"{ds}_s42.json")); m = jl(os.path.join(a.ref_root, REF[ds]))
        idres[ds] = bool(o and m and o.get("identity_exact") is True and o.get("negative_changes_codes") is True
                         and fin(g(o, "retrieval_BIOG", "CURRENT", "mAP_DB_all")) and fin(m.get("eval_mAP_at_R"))
                         and g(o, "retrieval_BIOG", "CURRENT", "mAP_DB_all") == m.get("eval_mAP_at_R") and (o.get("patched_quantizer_calls") or 0) > 0
                         and g(o, "routing_modes", "Tp") == ["text"] and "text" not in (g(o, "routing_modes", "D") or ["text"]))
    L += ["Identity controls (s42 per dataset; identity codes == CURRENT, collapsed-centre negative changes codes, CURRENT DB_all == existing BIOG "
          "offline_mideval): " + ", ".join(f"{ds} {'pass' if v else 'FAIL / missing'}" for ds, v in idres.items()), ""]
    res = {}; complete = all(idres.values())
    for ds in DS:
        O = [jl(os.path.join(a.in_dir, f"{ds}_s{s}.json")) for s in SEEDS]
        if not all(core_ok(o) for o in O):
            L += [f"## {NAME[ds]}", "", "INCOMPLETE — a seed is missing, a gate input is non-finite, or a routing / patch check failed", ""]; complete = False; continue
        ag = {k: np.array([[o["slots"][m]["agreement_B"][k] if fin(g(o, "slots", m, "agreement_B", k)) else np.nan for m in SL] for o in O]) for k in ("CURRENT", "RCP", "RCD_A_ref")}
        mp = {k: np.array([g(o, "retrieval_BIOG", k, "mAP_DB_half_B") if fin(g(o, "retrieval_BIOG", k, "mAP_DB_half_B")) else np.nan for o in O]) for k in ("CURRENT", "RCP", "RCD_A_ref")}
        dm = mp["RCP"] - mp["CURRENT"]; mC, mR = ag["CURRENT"].mean(0), ag["RCP"].mean(0)
        agree_pass = bool(all(mR[i] > mC[i] for i in range(4))); map_pass = bool(dm.mean() >= -.008)
        res[ds] = {"agree_CURRENT": mC.tolist(), "agree_RCP": mR.tolist(), "agree_RCD_ref": np.nanmean(ag["RCD_A_ref"], 0).tolist(),
                   "dmAP_per_seed": dm.tolist(), "dmAP": float(dm.mean()), "agree_pass": agree_pass, "map_pass": map_pass, "pass": agree_pass and map_pass}
        opt = lambda *p: [g(o, *p) for o in O] if all(fin(g(o, *p)) for o in O) else None
        mean_or = lambda xs, fmt: fmt(float(np.mean(xs))) if xs is not None else "missing"
        rmiss = report_missing(O); res[ds]["report_missing"] = rmiss
        L += [f"## {NAME[ds]}", "",
              f"DB half B {g(O[0], 'map_at_r', 'DB_half_B')} rows (configured R {g(O[0], 'map_at_r', 'configured_R')}, effective {g(O[0], 'map_at_r', 'effective_R_half_B')}); "
              f"required report values: {'complete' if not rmiss else 'MISSING / non-finite: ' + ', '.join(rmiss)}", "",
              "| reading | CURRENT | RC-P | RC-D ref (half A) |", "|---|---|---|---|",
              f"| agreement with fixed teacher target, slots 1-4 | {' / '.join(map(f3, mC))} | {' / '.join(map(f3, mR))} | {' / '.join(map(f3, res[ds]['agree_RCD_ref']))} |",
              f"| val mAP@R, DB = half B | {f4(np.mean(mp['CURRENT']))} | {f4(np.mean(mp['RCP']))} (Δ {dm.mean():+.4f}; {' / '.join(f'{x:+.4f}' for x in dm)}) | "
              f"{f4(np.nanmean(mp['RCD_A_ref']))} (Δ {np.nanmean(mp['RCD_A_ref'] - mp['CURRENT']):+.4f}) |"]
        for k, lab in (("half_B_U_over_N", "U/N, half B"), ("half_B_pair_collision", "pair collision, half B")):
            fm = (lambda v: f"{v:.2e}") if "pair" in k else f3
            L.append(f"| {lab} | " + " | ".join(mean_or(opt("retrieval_BIOG", v, k), fm) for v in ("CURRENT", "RCP", "RCD_A_ref")) + " |")
        sup = [[g(o, "slots", m, "teacher_support_A", c) for m in SL] for o in O for c in ("cells_0", "cells_1", "cells_lt5")]
        cod = {k: [[g(o, "slots", m, "codon", k) for m in SL] for o in O] for k in ("codewords_codon_changed", "codewords_per_codon_B_CURRENT", "codewords_per_codon_B_RCP")}
        cm = lambda X: " / ".join(f3(v) for v in np.mean(np.array(X, dtype=float), 0)) if all(fin(v) for r in X for v in r) else "missing"
        sm = lambda c: " / ".join(f"{v:.1f}" for v in np.mean(np.array([[g(o, 'slots', m, 'teacher_support_A', c) for m in SL] for o in O], dtype=float), 0)) \
            if all(fin(v) for r in sup for v in r) else "missing"
        L += [f"| teacher cells on half A with 0 / 1 / <5 members (slots 1-4) | {sm('cells_0')} ; {sm('cells_1')} ; {sm('cells_lt5')} | | |",
              f"| codewords whose codon changes under RC-P (slots 1-4) | | {cm(cod['codewords_codon_changed'])} | |",
              f"| codewords per codon among used codewords, half B (slots 1-4) | {cm(cod['codewords_per_codon_B_CURRENT'])} | {cm(cod['codewords_per_codon_B_RCP'])} | |", "",
              f"gate: agreement RC-P > CURRENT on all 4 slots {'✓' if agree_pass else '✗'}; Δ mAP@R >= -.008 {'✓' if map_pass else '✗'} -> {'pass' if res[ds]['pass'] else 'fail'}", ""]
    report_ok = complete and len(res) == 3 and not any(v["report_missing"] for v in res.values())
    if complete and len(res) == 3 and not report_ok:
        n = sum(v["pass"] for v in res.values()); verdict = "HOLD"
        L += [f"R0 gate: HOLD — the numeric gate reads {n} of 3, but a required report value is missing / non-finite (see the dataset sections); no verdict"]
    elif complete and len(res) == 3:
        n = sum(v["pass"] for v in res.values()); verdict = "PASS" if n == 3 else "FAIL"
        L += [f"R0 gate (pre-registered): {n} of 3 datasets pass -> {verdict}" + (" (mechanism pre-check only; R1 is decided by the supervision)" if n == 3 else
              " (this fixed candidate ends at this cost; not a refutation of the EMA or teacher-membership family)")]
    else:
        verdict = "INCOMPLETE"; L += ["R0 gate: INCOMPLETE / HOLD — no gate reading (missing / non-finite input or a failed control)"]
    json.dump({"verdict": verdict, "identity_controls": idres, "datasets": res}, open(a.out_json, "w"), indent=1)
    open(a.out_md, "w").write("\n".join(L) + "\n"); print("\n".join(L[-3:])); print("verdict:", verdict)


if __name__ == "__main__":
    main()
