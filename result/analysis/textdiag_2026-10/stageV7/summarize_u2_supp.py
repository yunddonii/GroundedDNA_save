"""Stage V7 U2 r2-aligned semantic supplement with declared deviations (2026-11-13; PREREGISTRATION_U2_SUPP.md + its correction).
Reported APART from the PREREGISTRATION_U2 screen. It is NOT a verified original-r2 contribution verdict: original_r2_verified is stored as
false / not evaluated (deviations in DEVIATIONS). Each arm vs CURRENT seed 42, three states (PASS / FAIL / NOT ESTABLISHED):
  (a) E1 up >= Delta_gain on >= 3 / 4 axes in >= 2 / 3 datasets          (as the screen)
  (b) N1 not down by more than Delta_gain on any axis                      (as the screen)
  (c) S2 decoder at theta .5: precision not down by more than .02 (untestable if either arm covers < 50 held-out images) and
      coverage not down by more than .05 (untestable if either arm has < 50 known held-out images)
  (d) S1 known-only U1 per axis and P(collision | no shared label) per dataset: ratio <= 1.10 when the CURRENT count >= 50, else untestable
  (e) floors: mAP@R >= CURRENT - .02, >= 32 of 64 codewords on every local slot
Positive controls first: every near_supp all_pairs block equals the pre-registered near output of the same run; every dec_supp scorer
output equals the pre-registered decoding output (D and coverage, 1e-9). Inputs under out_v2 (U2_VERSION=v2) or out (v1).
Usage: summarize_u2_supp.py  -> out_v2/SUMMARY_U2_SUPP.md, out_v2/summary_u2_supp.json; exit 0 complete, 1 incomplete or control failed."""
import importlib.machinery, importlib.util, json, os, sys

V7 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V7)
from u2_supp_lib import ratio_state, precision_state, combine, PRIMARY_THETA, MIN_COUNT   # noqa: E402
_sp = importlib.util.spec_from_loader("summarize_u2", importlib.machinery.SourceFileLoader("summarize_u2", os.path.join(V7, "summarize_u2.py")))
U = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(U)
GROUPS, ARMS, SEEDS, AXN = U.GROUPS, U.ARMS, U.SEEDS, U.AXN
TH = f"{PRIMARY_THETA:.1f}"
DEVIATIONS = [
    "S1 vocabulary: the legacy a3_v2 max_df .20 filter estimated on the evaluated held-out rows, not an opt_train-fixed vocabulary (r2 section 6)",
    "S2 vocabulary: the decoding reading's distinctive vocabulary (opt_train captions); confidence is a training frequency, not a calibrated probability",
    "S3: r2's image-bootstrap upper bound for counts below 50 is not implemented; such items are untestable -> NOT ESTABLISHED (conservative substitute)",
    "known rows: need 2 for a colour axis (code) vs non-empty (prose); inactive for the v6 axes used here"]


def jl(p):
    return U.jl(p)


def s1(arm, g, s):
    r = jl(os.path.join(U.OUT, arm, "near_supp", f"{g}_s{s}.json"))
    if not r:
        return None
    o = {}
    for i, (ax, v) in enumerate(r["per_axis"].items()):
        k = v["known_pairs"]; bd = k["by_distance"]; n0, s0 = bd["0"]["n"], bd["0"]["share"]
        sp = r.get("supplement_S1", {}).get("per_axis", {}).get(ax, {})
        o[i] = {"axis": ax, "U1k": (n0 - s0) / max(1, k["pairs"] - k["share_pairs"]), "U1k_count": n0 - s0,
                "known_nonshare_pairs": k["pairs"] - k["share_pairs"], "all_pairs": v["all_pairs"], "known_rows": sp.get("known_rows"), "rows": sp.get("rows")}
    return o


def s2(arm, g, s):
    r = jl(os.path.join(U.OUT, arm, "dec_supp", f"{g}_s{s}.json")); sc = jl(os.path.join(U.OUT, arm, "dec_supp", f"{g}_s{s}.scorer.json")) or {}
    return None if not r else [dict(a["by_theta"][TH], n_known=a["n_known_heldout"], n_total=sc.get("n_heldout")) for a in r["per_axis"]]


def controls(R):
    res = {}
    for g in GROUPS:
        for arm, seeds in (("CURRENT", SEEDS), ("U2T", (42,)), ("U2TP", (42,))):
            for s in seeds:
                a, b = jl(os.path.join(U.OUT, arm, "near_supp", f"{g}_s{s}.json")), jl(os.path.join(U.OUT, arm, "near", f"{g}_s{s}.json"))
                res[f"near_supp all_pairs = near {arm} {g} s{s}"] = bool(a and b) and all(a["per_axis"][ax]["all_pairs"] == b["per_axis"][ax]["all_pairs"] for ax in b["per_axis"])
                x, y = jl(os.path.join(U.OUT, arm, "dec_supp", f"{g}_s{s}.scorer.json")), jl(os.path.join(U.OUT, arm, "decoding", f"{g}_s{s}.json"))
                good = bool(x and y)
                if good:
                    for lvl in ("codon", "codeword"):
                        for key in ("D_slot_by_axis", "coverage"):
                            good &= all(abs(x[lvl][key][i][j] - y[lvl][key][i][j]) <= 1e-9 for i in range(4) for j in range(4))
                res[f"dec_supp scorer = decoding {arm} {g} s{s}"] = good
    return res


def arm_states(A, C, dg, usage_slots):
    """One dataset: per-item states of arm A vs CURRENT s42 C. Returns (dict of item -> (value, state), E1-up axis count)."""
    it = {}
    for i in range(4):
        it[f"N1 {AXN[i]}"] = (A["near"][i]["N1"] - C["near"][i]["N1"], "ok" if A["near"][i]["N1"] - C["near"][i]["N1"] >= -dg["N1"][i] else "FAIL")
        it[f"decoder precision {AXN[i]}"] = precision_state(A["s2"][i], C["s2"][i])
        cov_ok = A["s2"][i]["n_known"] >= MIN_COUNT and C["s2"][i]["n_known"] >= MIN_COUNT
        dc = (A["s2"][i]["coverage"] or 0.0) - (C["s2"][i]["coverage"] or 0.0)
        it[f"decoder coverage {AXN[i]}"] = (dc, ("FAIL" if dc < -.05 else "ok") if cov_ok else "untestable")
        it[f"U1 known-only {AXN[i]}"] = ratio_state(A["s1"][i]["U1k"], C["s1"][i]["U1k"], C["s1"][i]["U1k_count"])
    it["P(collision | no shared label)"] = ratio_state(A["coll"]["unrelated_pair_collision"], C["coll"]["unrelated_pair_collision"], C["coll"]["unrelated_colliding_pairs"])
    fl = A["mAP"] >= C["mAP"] - .02 and all(x["used"] >= 32 for x in usage_slots.values())
    it["floors"] = (None, "ok" if fl else "FAIL")
    n_up = sum(1 for i in range(4) if A["near"][i]["E1"] - C["near"][i]["E1"] >= dg["E1"][i])
    return it, n_up


def relative_harm(T, P):
    st = [ratio_state(P["s1"][i]["U1k"], T["s1"][i]["U1k"], T["s1"][i]["U1k_count"])[1] for i in range(4)]
    st.append(ratio_state(P["coll"]["unrelated_pair_collision"], T["coll"]["unrelated_pair_collision"], T["coll"]["unrelated_colliding_pairs"])[1])
    return combine(st)


def main(write=True):
    R, miss = {}, []
    for g in GROUPS:
        R[g] = {}
        for arm, seeds in (("CURRENT", SEEDS), ("U2T", (42,)), ("U2TP", (42,))):
            for s in seeds:
                r = {"near": U.near(arm, g, s), "coll": U.coll(arm, g, s), "mAP": U.mid(arm, g, s), "s1": s1(arm, g, s), "s2": s2(arm, g, s)}
                miss += [f"{arm} {g} s{s} {k}" for k, v in r.items() if v is None]
                R[g][(arm, s)] = r
        R[g]["usage"] = U.usage(g)
        miss += [f"{a} {g} usage" for a in ARMS if not R[g]["usage"][a]]
    pcs = controls(R) if not miss else {}
    L = [f"# Stage V7 U2 {U.V} — r2-aligned semantic supplement with declared deviations (PREREGISTRATION_U2_SUPP.md)", "",
         "Reported apart from the PREREGISTRATION_U2 screen. original_r2_verified = false (not evaluated): no PASS below is a verified original-r2 contribution PASS. "
         "S1 U1 = known-only (both rows have >= 1 element after the df filter), held-out rows; "
         f"S2 = opt_train-fitted decoder (support >= 5, confidence >= {TH}, a training frequency, not a calibrated probability) read on held-out known images, "
         "conditional on the decoding vocabulary and on known rows (no all-image or all-concept claim); collisions = opt_train DB. Seed 42, no test.", "",
         "Declared deviations:"] + [f"- {d}" for d in DEVIATIONS] + ["",
         "## Positive controls", ""] + [f"- [{'PASS' if v else 'FAIL'}] {k}" for k, v in pcs.items()]
    if miss or not all(pcs.values()):
        L += ["", "Missing: " + ", ".join(miss) if miss else "", "INCOMPLETE: no reading is interpreted."]
        if write:
            open(os.path.join(U.OUT, "SUMMARY_U2_SUPP.md"), "w").write("\n".join(L) + "\n")
        print("\n".join(L)); return 1, None
    out = {"label": "r2-aligned semantic supplement with declared deviations", "original_r2_verified": False,
           "original_r2_verified_note": "not evaluated; deviations listed", "deviations": DEVIATIONS, "positive_controls": pcs, "groups": {}, "verdict": {}}
    for g in GROUPS:
        C = [R[g][("CURRENT", s)] for s in SEEDS]; c42 = R[g][("CURRENT", 42)]
        dg = {rd: [max(.02, max(c["near"][i][rd] for c in C) - min(c["near"][i][rd] for c in C)) for i in range(4)] for rd in ("E1", "N1")}
        out["groups"][g] = {"delta_gain": dg, "arms": {}}
        L += ["", f"## {g}", "", "| item | " + " | ".join(f"{a} value / state" for a in ARMS) + " |", "|---|---|---|"]
        rows = {}
        for a in ARMS:
            it, n_up = arm_states(R[g][(a, 42)], c42, dg, R[g]["usage"][a]["slots"])
            out["groups"][g]["arms"][a] = {"E1_up_axes": n_up, "items": {k: {"value": v, "state": st} for k, (v, st) in it.items()}}
            for k, (v, st) in it.items():
                rows.setdefault(k, []).append(("-" if v is None else f"{v:.4g}") + f" / {st}")
        for k, vs in rows.items():
            L.append(f"| {k} | " + " | ".join(vs) + " |")
        for i in range(4):
            L.append(f"| (reported) known-only U1 (count; known rows / rows) {AXN[i]}: CURRENT / U2T / U2TP | " + " / ".join(f"{R[g][(x, 42)]['s1'][i]['U1k']:.4g} ({R[g][(x, 42)]['s1'][i]['U1k_count']}; {R[g][(x, 42)]['s1'][i].get('known_rows')} / {R[g][(x, 42)]['s1'][i].get('rows')})" for x in ("CURRENT",) + ARMS) + " | |")
            L.append(f"| (reported) decoder precision / coverage {AXN[i]}: CURRENT / U2T / U2TP | " + " / ".join(
                f"{'-' if R[g][(x, 42)]['s2'][i]['precision'] is None else '%.3f' % R[g][(x, 42)]['s2'][i]['precision']} / {R[g][(x, 42)]['s2'][i]['coverage'] or 0:.3f} (covered {R[g][(x, 42)]['s2'][i]['covered']} / known {R[g][(x, 42)]['s2'][i]['n_known']} / total {R[g][(x, 42)]['s2'][i].get('n_total')})" for x in ("CURRENT",) + ARMS) + " | |")
    for a in ARMS:
        n_a = sum(1 for g in GROUPS if out["groups"][g]["arms"][a]["E1_up_axes"] >= 3)
        states = ["ok" if n_a >= 2 else "FAIL"] + [v["state"] for g in GROUPS for v in out["groups"][g]["arms"][a]["items"].values()]
        out["verdict"][a] = {"a_datasets": n_a, "state": combine(states),
                             "untestable": [f"{g}: {k}" for g in GROUPS for k, v in out["groups"][g]["arms"][a]["items"].items() if v["state"] == "untestable"]}
    passing = [a for a in ARMS if out["verdict"][a]["state"] == "PASS"]
    if not passing:
        cand, why = None, "no arm has a PASS under the r2-aligned supplement"
    elif len(passing) == 1:
        cand, why = passing[0], "only this arm passes"
    else:
        dgs = {g: out["groups"][g]["delta_gain"] for g in GROUPS}
        tbeats = sum(1 for g in GROUPS if sum(1 for i in range(4) if R[g][("U2T", 42)]["near"][i]["E1"] - R[g][("U2TP", 42)]["near"][i]["E1"] >= dgs[g]["E1"][i]) >= 3) >= 2
        rel = {g: relative_harm(R[g][("U2T", 42)], R[g][("U2TP", 42)]) for g in GROUPS}
        cand, why = ("U2T", "both pass; U2T exceeds U2TP on E1") if tbeats else \
                    ("U2T", "both pass; U2TP harm relative to U2T not shown ok: " + ", ".join(f"{g} {h}" for g, h in rel.items() if h != "PASS")) if any(h != "PASS" for h in rel.values()) else \
                    ("U2TP", "both pass; U2TP by design preference, not an empirical claim")
    out["candidate"] = cand; out["candidate_reason"] = why
    L += ["", "## Verdict (r2-aligned semantic supplement with declared deviations; separate from the PREREGISTRATION_U2 screen; original_r2_verified = false)", ""]
    L += [f"- {a}: (a) on {out['verdict'][a]['a_datasets']} / 3 datasets; {out['verdict'][a]['state']}" + (f" (untestable: {'; '.join(out['verdict'][a]['untestable'])})" if out['verdict'][a]['untestable'] else "") for a in ARMS]
    L += [f"- Candidate under the r2-aligned supplement: {cand or 'none'} ({why}); not a verified original-r2 contribution"]
    if write:
        json.dump(out, open(os.path.join(U.OUT, "summary_u2_supp.json"), "w"), indent=1, default=str)
        open(os.path.join(U.OUT, "SUMMARY_U2_SUPP.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L)); return 0, out


if __name__ == "__main__":
    sys.exit(main()[0])
