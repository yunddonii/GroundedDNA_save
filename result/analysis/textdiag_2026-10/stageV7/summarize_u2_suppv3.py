"""Stage V7 U2 v3 (U2S) — r2-aligned semantic supplement with declared deviations, armwise (2026-11-14; PREREGISTRATION_U2_SUPP.md and its
correction, PREREGISTRATION_U2_V3.md section 3). New file for the v3 namespace; summarize_u2_supp.py (v1 / v2) is unchanged and supplies
every metric definition used here (s1, s2, arm_states, relative_harm, DEVIATIONS; u2_supp_lib thresholds). Only two things are new:
the v3 namespace (out_v3, tags ...v3...) and the handling of an arm that was not admitted by the v3 usage gate.
  - Arms come from a valid out_v3/gates_ok.json (summarize_u2v3.admitted()). Without one nothing is read or written (exit 1).
  - A non-admitted arm is NOT ADMITTED: no reader is called for it, it is never PASS and never a candidate. Supplement outputs that exist
    for it, or a missing reading / failed positive control of an admitted arm, give INCOMPLETE (exit 1).
  - With one admitted arm the candidate can only be that arm with a PASS; the relative-harm comparison between the arms is not evaluated.
  - original_r2_verified stays false (not evaluated); no PASS here is a verified original-r2 contribution PASS.
Usage: summarize_u2_suppv3.py -> out_v3/SUMMARY_U2_SUPP.md, out_v3/summary_u2_supp.json; exit 0 complete, 1 otherwise."""
import importlib.machinery, importlib.util, json, os, sys

V7 = os.path.dirname(os.path.abspath(__file__))


def _load(name, fn):
    ld = importlib.machinery.SourceFileLoader(name, os.path.join(V7, fn)); m = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, ld)); ld.exec_module(m); return m


S3 = _load("summarize_u2v3_for_supp", "summarize_u2v3.py")         # v3 namespace + admitted()
P = _load("summarize_u2_supp_base", "summarize_u2_supp.py")         # unchanged supplement definitions
B = S3.B; P.U = B                                                     # the base supplement readers now read the v3 namespace
GROUPS, ARMS, SEEDS, AXN = B.GROUPS, B.ARMS, B.SEEDS, B.AXN
SUPP_READINGS = ("near_supp", "dec_supp")


def controls(arms):
    """The positive controls of summarize_u2_supp.controls, for CURRENT and the admitted arms only."""
    res = {}
    for g in GROUPS:
        for arm, seeds in [("CURRENT", SEEDS)] + [(a, (42,)) for a in arms]:
            for s in seeds:
                a, b = B.jl(os.path.join(B.OUT, arm, "near_supp", f"{g}_s{s}.json")), B.jl(os.path.join(B.OUT, arm, "near", f"{g}_s{s}.json"))
                res[f"near_supp all_pairs = near {arm} {g} s{s}"] = bool(a and b) and all(a["per_axis"][ax]["all_pairs"] == b["per_axis"][ax]["all_pairs"] for ax in b["per_axis"])
                x, y = B.jl(os.path.join(B.OUT, arm, "dec_supp", f"{g}_s{s}.scorer.json")), B.jl(os.path.join(B.OUT, arm, "decoding", f"{g}_s{s}.json"))
                good = bool(x and y)
                if good:
                    for lvl in ("codon", "codeword"):
                        for key in ("D_slot_by_axis", "coverage"):
                            good &= all(abs(x[lvl][key][i][j] - y[lvl][key][i][j]) <= 1e-9 for i in range(4) for j in range(4))
                res[f"dec_supp scorer = decoding {arm} {g} s{s}"] = good
    return res


def absent_clean(a):
    return not any(os.path.exists(os.path.join(B.OUT, a, k)) for k in SUPP_READINGS + S3.READINGS)


def main(write=True):
    adm = S3.admitted()
    if adm is None:
        print("no valid out_v3/gates_ok.json (v3, armwise, at least one admitted arm): the supplement is not summarised"); return 1, None
    absent = [a for a in ARMS if a not in adm]; dirty = [a for a in absent if not absent_clean(a)]
    R, miss = {}, []
    for g in GROUPS:
        R[g] = {}
        for arm, seeds in [("CURRENT", SEEDS)] + [(a, (42,)) for a in adm]:
            for s in seeds:
                r = {"near": B.near(arm, g, s), "coll": B.coll(arm, g, s), "mAP": B.mid(arm, g, s), "s1": P.s1(arm, g, s), "s2": P.s2(arm, g, s)}
                miss += [f"{arm} {g} s{s} {k}" for k, v in r.items() if v is None]
                R[g][(arm, s)] = r
        R[g]["usage"] = S3.usage(g, adm)
        miss += [f"{a} {g} usage" for a in adm if not R[g]["usage"][a]]
    pcs = controls(adm) if not miss else {}
    L = ["# Stage V7 U2 v3 (U2S) — r2-aligned semantic supplement with declared deviations (PREREGISTRATION_U2_SUPP.md; armwise per PREREGISTRATION_U2_V3.md)", "",
         "Arms: U2T = U2ST, U2TP = U2STP. Admitted by the v3 usage gate: " + ", ".join(adm) + ("; NOT ADMITTED: " + ", ".join(absent) if absent else "") + ".",
         "Reported apart from the PREREGISTRATION_U2 screen. original_r2_verified = false (not evaluated): no PASS below is a verified original-r2 contribution PASS. "
         "S1 U1 = known-only (both rows have >= 1 element after the df filter), held-out rows; "
         f"S2 = opt_train-fitted decoder (support >= 5, confidence >= {P.TH}, a training frequency, not a calibrated probability) read on held-out known images, "
         "conditional on the decoding vocabulary and on known rows (no all-image or all-concept claim); collisions = opt_train DB. Seed 42, no test.", "",
         "Declared deviations:"] + [f"- {d}" for d in P.DEVIATIONS] + ["",
         "## Positive controls", ""] + [f"- [{'PASS' if v else 'FAIL'}] {k}" for k, v in pcs.items()]
    if miss or dirty or not pcs or not all(pcs.values()):
        if miss:
            L += ["", "Missing: " + ", ".join(miss)]
        if dirty:
            L += ["", "Inconsistent: outputs exist for an arm that was not admitted: " + ", ".join(dirty)]
        L += ["", "INCOMPLETE: no reading is interpreted."]
        if write:
            open(os.path.join(B.OUT, "SUMMARY_U2_SUPP.md"), "w").write("\n".join(L) + "\n")
        print("\n".join(L)); return 1, None
    out = {"version": "v3", "label": "r2-aligned semantic supplement with declared deviations", "original_r2_verified": False,
           "original_r2_verified_note": "not evaluated; deviations listed", "deviations": P.DEVIATIONS, "admitted": adm, "not_admitted": absent,
           "positive_controls": pcs, "groups": {}, "verdict": {}}
    for g in GROUPS:
        C = [R[g][("CURRENT", s)] for s in SEEDS]; c42 = R[g][("CURRENT", 42)]
        dg = {rd: [max(.02, max(c["near"][i][rd] for c in C) - min(c["near"][i][rd] for c in C)) for i in range(4)] for rd in ("E1", "N1")}
        out["groups"][g] = {"delta_gain": dg, "arms": {}}
        L += ["", f"## {g}", "", "| item | " + " | ".join(f"{a} value / state" for a in adm) + " |", "|---|" + "---|" * len(adm)]
        rows = {}
        for a in adm:
            it, n_up = P.arm_states(R[g][(a, 42)], c42, dg, R[g]["usage"][a]["slots"])
            out["groups"][g]["arms"][a] = {"E1_up_axes": n_up, "items": {k: {"value": v, "state": st} for k, (v, st) in it.items()}}
            for k, (v, st) in it.items():
                rows.setdefault(k, []).append(("-" if v is None else f"{v:.4g}") + f" / {st}")
        for k, vs in rows.items():
            L.append(f"| {k} | " + " | ".join(vs) + " |")
        shown = ["CURRENT"] + adm
        for i in range(4):
            L.append(f"| (reported) known-only U1 (count; known rows / rows) {AXN[i]}: {' / '.join(shown)} | " + " / ".join(
                f"{R[g][(x, 42)]['s1'][i]['U1k']:.4g} ({R[g][(x, 42)]['s1'][i]['U1k_count']}; {R[g][(x, 42)]['s1'][i].get('known_rows')} / {R[g][(x, 42)]['s1'][i].get('rows')})" for x in shown) + " |" + " |" * (len(adm) - 1))
            L.append(f"| (reported) decoder precision / coverage {AXN[i]}: {' / '.join(shown)} | " + " / ".join(
                f"{'-' if R[g][(x, 42)]['s2'][i]['precision'] is None else '%.3f' % R[g][(x, 42)]['s2'][i]['precision']} / {R[g][(x, 42)]['s2'][i]['coverage'] or 0:.3f} "
                f"(covered {R[g][(x, 42)]['s2'][i]['covered']} / known {R[g][(x, 42)]['s2'][i]['n_known']} / total {R[g][(x, 42)]['s2'][i].get('n_total')})" for x in shown) + " |" + " |" * (len(adm) - 1))
    for a in adm:
        n_a = sum(1 for g in GROUPS if out["groups"][g]["arms"][a]["E1_up_axes"] >= 3)
        states = ["ok" if n_a >= 2 else "FAIL"] + [v["state"] for g in GROUPS for v in out["groups"][g]["arms"][a]["items"].values()]
        out["verdict"][a] = {"a_datasets": n_a, "state": P.combine(states),
                             "untestable": [f"{g}: {k}" for g in GROUPS for k, v in out["groups"][g]["arms"][a]["items"].items() if v["state"] == "untestable"]}
    for a in absent:
        out["verdict"][a] = {"a_datasets": None, "state": "NOT ADMITTED", "untestable": []}      # no reading exists; never PASS, never a zero gain
    passing = [a for a in adm if out["verdict"][a]["state"] == "PASS"]
    if not passing:
        cand, why = None, "no admitted arm has a PASS under the r2-aligned supplement"
    elif len(adm) < len(ARMS):
        cand, why = passing[0], f"only admitted arm, with a PASS; {', '.join(absent)} was not admitted and its results are NOT ESTABLISHED"
    elif len(passing) == 1:
        cand, why = passing[0], "only this arm passes"
    else:
        dgs = {g: out["groups"][g]["delta_gain"] for g in GROUPS}
        tbeats = sum(1 for g in GROUPS if sum(1 for i in range(4) if R[g][("U2T", 42)]["near"][i]["E1"] - R[g][("U2TP", 42)]["near"][i]["E1"] >= dgs[g]["E1"][i]) >= 3) >= 2
        rel = {g: P.relative_harm(R[g][("U2T", 42)], R[g][("U2TP", 42)]) for g in GROUPS}
        cand, why = ("U2T", "both pass; U2T exceeds U2TP on E1") if tbeats else \
                    ("U2T", "both pass; U2TP harm relative to U2T not shown ok: " + ", ".join(f"{g} {h}" for g, h in rel.items() if h != "PASS")) if any(h != "PASS" for h in rel.values()) else \
                    ("U2TP", "both pass; U2TP by design preference, not an empirical claim")
    out["candidate"] = cand; out["candidate_reason"] = why
    L += ["", "## Verdict (r2-aligned semantic supplement with declared deviations; separate from the PREREGISTRATION_U2 screen; original_r2_verified = false)", ""]
    for a in ARMS:
        if a in absent:
            L.append(f"- {a}: NOT ADMITTED (v3 usage gate); no cell ran; NOT ESTABLISHED, neither a pass nor a zero gain")
        else:
            v = out["verdict"][a]; L.append(f"- {a}: (a) on {v['a_datasets']} / 3 datasets; {v['state']}" + (f" (untestable: {'; '.join(v['untestable'])})" if v["untestable"] else ""))
    L += [f"- Candidate under the r2-aligned supplement: {cand or 'none'} ({why}); not a verified original-r2 contribution"]
    if write:
        json.dump(out, open(os.path.join(B.OUT, "summary_u2_supp.json"), "w"), indent=1, default=str)
        open(os.path.join(B.OUT, "SUMMARY_U2_SUPP.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L)); return 0, out


if __name__ == "__main__":
    sys.exit(main()[0])
