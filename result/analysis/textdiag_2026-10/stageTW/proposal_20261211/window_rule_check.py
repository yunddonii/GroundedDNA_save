"""Apply the contribution rule of PROPOSAL_TOPP_WINDOW_20261211.md §2 to the evidence JSON (no other input).
POST HOC: the rule was written on 2026-12-11 after the stage-TW results had been read. One rule for every dataset and axis
(no slot / axis identity used). Status quo = the current CURRENT-BU0 window; the TW window is recommended only if it passes.

R1 slot specificity kept : under TW, own-other > 0 in 3/3 seeds for every own axis.
R2 own reading not harmed: no own axis with own-slot AP marked ▼ (paired bootstrap) in >= 2/3 seeds.
R3 sharing not less selective: no own axis where, in >= 2/3 seeds, exact own-slot precision falls AND U1 rises (same seed).
R4 retrieval guard       : D1-D4 "no harm".
R5 gain exists           : some own axis with ▲ in >= 2/3 seeds, or with precision up AND U1 down in >= 2/3 seeds.
TW passes iff R1-R5 hold at BOTH endpoints (P and L).
Usage: window_rule_check.py EVIDENCE_JSON OUT_JSON OUT_MD
"""
import hashlib
import json
import os
import sys

ev = json.load(open(sys.argv[1]))
res = {"evidence": {"path": os.path.abspath(sys.argv[1]), "sha256": hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()},
       "this_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(), "datasets": {}}
L = []
w = L.append
w("# Rule check: TW window vs current window (post hoc rule, PROPOSAL_TOPP_WINDOW_20261211.md §2)")
w("")
w("| dataset | endpoint | R1 own−other>0 3/3 | R2 no own AP ▼≥2/3 | R3 no (prec↓ & U1↑)≥2/3 | R4 D1–D4 | R5 gain | failing axes |")
w("|---|---|---|---|---|---|---|---|")
for ds, D in ev["datasets"].items():
    out = {}
    for end, E in D.items():
        r1, r2, r3, r5, fails = True, True, True, False, []
        for axis, a in E["axes"].items():
            oo = sum(1 for x in a["own_minus_other_BU0TW"] if x is not None and x > 0)
            down = a["own_ap_marks"].count("▼")
            up = a["own_ap_marks"].count("▲")
            worse = sum(1 for pb, pt, ub, ut in zip(a["precision_BU0"], a["precision_BU0TW"], a["U1_BU0"], a["U1_BU0TW"]) if pt < pb and ut > ub)
            better = sum(1 for pb, pt, ub, ut in zip(a["precision_BU0"], a["precision_BU0TW"], a["U1_BU0"], a["U1_BU0TW"]) if pt > pb and ut < ub)
            if oo < 3:
                r1 = False; fails.append(f"{axis}: own−other>0 {oo}/3")
            if down >= 2:
                r2 = False; fails.append(f"{axis}: own AP ▼ {down}/3")
            if worse >= 2:
                r3 = False; fails.append(f"{axis}: prec↓&U1↑ {worse}/3")
            if up >= 2 or better >= 2:
                r5 = True
        r4 = E["retrieval_guard"]["status"] == "no harm"
        out[end] = {"R1": r1, "R2": r2, "R3": r3, "R4": r4, "R5": r5, "pass": r1 and r2 and r3 and r4 and r5, "failing": fails}
        yn = lambda b: "pass" if b else "FAIL"
        w(f"| {ds} | {end} | {yn(r1)} | {yn(r2)} | {yn(r3)} | {yn(r4)} | {'yes' if r5 else 'no'} | {'; '.join(fails) or '—'} |")
    tw = all(v["pass"] for v in out.values())
    out["recommend"] = "TW" if tw else "current"
    out["recommended_window"] = ev["windows"]["BU0TW" if tw else "BU0"][ds]
    res["datasets"][ds] = out
# sensitivity: the same evidence under looser variants of the rule (reported, not used for the recommendation)
VAR = {"drop R3": ("R1", "R2", "R4", "R5"), "drop R5": ("R1", "R2", "R3", "R4"), "drop R3 and R5": ("R1", "R2", "R4")}
w("")
w("Sensitivity (same evidence, looser rule; TW recommended only if the kept rules pass at P and at L):")
w("")
w("| dataset | full rule | " + " | ".join(VAR) + " | P only (full rule) |")
w("|---|---|" + "---|" * len(VAR) + "---|")
for ds, o in res["datasets"].items():
    cells = []
    for name, keep in VAR.items():
        ok = all(all(o[e][k] for k in keep) for e in ("P", "L"))
        cells.append("TW" if ok else "current")
        o.setdefault("sensitivity", {})[name] = "TW" if ok else "current"
    o["sensitivity"]["P only"] = "TW" if o["P"]["pass"] else "current"
    w(f"| {ds} | {o['recommend']} | " + " | ".join(cells) + f" | {o['sensitivity']['P only']} |")
w("")
for ds, o in res["datasets"].items():
    w(f"- {ds}: recommended window (tau_min, tau_max) = {tuple(o['recommended_window'])} ({'TW' if o['recommend'] == 'TW' else 'current CURRENT-BU0 window kept'}).")
with open(sys.argv[2], "w") as f:
    json.dump(res, f, indent=1, allow_nan=False)
with open(sys.argv[3], "w") as f:
    f.write("\n".join(L) + "\n")
print("\n".join(L))
