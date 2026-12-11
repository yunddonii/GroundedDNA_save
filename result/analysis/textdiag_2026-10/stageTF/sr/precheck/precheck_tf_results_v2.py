"""Precheck v2 of tf_results.py v2 (PREREGISTRATION_TF.md section 6 + AMEND1). Outputs only under the scratch directory argv[1]. No training,
no extraction, no new scoring: the whole-path tree is the one written by precheck v1 (argv[2] = <v1 scratch>/out; v1 record
precheck_tf_results.out, rc 0 for all 6 chains); W1 re-checks that tree against the stored TW evidence exactly, so a changed tree fails.
rev2 (parent decision TF_package_supervision_20261211: relabel, no new tie-break) adds: C8 the relabelled sensitivity 'P admission, P/L
tie-break' breaks a P tie with L exactly like the main choice; C9 status() three
states; C10 the 'retained' reason names each neighbour's status; W4 support context present, consistent across arms / seeds and equal to the
score file's coverage block; W5 the Markdown report renders the support / judged-exclusion table, the A-layer AP column, E1 in the response
curve, the claim form and the neighbour status; W6 the Flickr sensitivity under its new label = choose(P admissibility) with the main tie-break; C11 decide() wiring (rule stubbed
to pass): main and 'P admission, P/L tie-break' both BU0TFD via L. rev1 (genuine P-only tie-break) kept in precheck/v1_preserved/.
v1 text follows.
A  rule replay: the stored stage-TW evidence (topp_window_evidence_20261211.json, TW as a neighbour 'BU0TW') through tf_results.rule /
   admissible must reproduce window_rule_check_20261211.json exactly (R1-R5, pass, failing axes, recommendation, the 4 sensitivity variants).
C  choice logic on synthetic evidence: none / one / both admissible (larger worst-axis mean at P; P tie within 1e-4 -> L; both tied -> sparser);
   a None input -> NOT ESTABLISHED -> not admissible.
W  whole path, Flickr: stored stage-TW codes scored through the REAL chain steps (sr_score_v22.py in run_sandboxed.sh with 3 codes:
   BU0TFS := TW BU0TW code, BU0TFD := TW BU0TW code, BU0 := TW BU0 code; tf_sr_check contract; tf_pairs.py in the sandbox), P and L, seeds
   42-44, into a scratch out tree; tf_results.evidence() on that tree (out dir redirected; layer-1 table = TABLE_TW cells for both neighbours)
   must equal the stored Flickr evidence of TW (own AP, own-other, precision, E1, U1, marks; exactly) and the Flickr rule records for both
   neighbours must equal window_rule_check flickr; BU0 cross-check on Flickr: 0 mismatches; COCO / NUS (absent) -> NOT ESTABLISHED."""
import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRD = os.path.dirname(HERE)
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
SCR = sys.argv[1]
os.makedirs(SCR, exist_ok=False)
PY = sys.executable
SAND = os.path.join(TD, "stageSR/v22_check/run_sandboxed.sh")
spec = importlib.util.spec_from_file_location("tfr", os.path.join(SRD, "tf_results.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
EV = json.load(open(os.path.join(TD, "stageTW/proposal_20261211/out/topp_window_evidence_20261211.json")))
WR = json.load(open(os.path.join(TD, "stageTW/proposal_20261211/out/window_rule_check_20261211.json")))
res = {}


def tw_as_nb(E, nb="BU0TW"):
    """stored TW evidence -> the tf_results evidence layout for neighbour nb (values copied, nothing recomputed)."""
    out = {"axes": {}, "retrieval_guard": {nb: {"status": E["retrieval_guard"]["status"]}}, "not_established": []}
    for axis, a in E["axes"].items():
        out["axes"][axis] = {f"own_minus_other_{nb}": a["own_minus_other_BU0TW"], f"own_ap_marks_{nb}": a["own_ap_marks"],
                             "precision_BU0": a["precision_BU0"], f"precision_{nb}": a["precision_BU0TW"],
                             "U1_BU0": a["U1_BU0"], f"U1_{nb}": a["U1_BU0TW"], "own_ap_BU0": a["own_ap_BU0"], f"own_ap_{nb}": a["own_ap_BU0TW"]}
    return out


# ---- A
ok = True
for ds, D in EV["datasets"].items():
    recs = {end: M.rule(tw_as_nb(D[end]), "BU0TW") for end in ("P", "L")}
    for end in ("P", "L"):
        w = WR["datasets"][ds][end]
        ok &= all(recs[end][k] == w[k] for k in ("R1", "R2", "R3", "R4", "R5", "pass", "failing")) and recs[end]["not_established"] == []
    ok &= ("TW" if M.admissible(recs) else "current") == WR["datasets"][ds]["recommend"]
    for name, keep in M.VARIANTS.items():
        ok &= ("TW" if M.admissible(recs, keep) else "current") == WR["datasets"][ds]["sensitivity"][name]
    ok &= ("TW" if M.admissible(recs, ends=("P",)) else "current") == WR["datasets"][ds]["sensitivity"]["P only"]
res["A rule replay on stored TW evidence = window_rule_check_20261211 (3 datasets, P/L, variants)"] = ok


# ---- C
def syn(dS, dD):
    a = {"own_ap_BU0": [0.5, 0.5, 0.5], "own_ap_BU0TFS": [0.5 + dS] * 3, "own_ap_BU0TFD": [0.5 + dD] * 3}
    return {"axes": {"x": a}}


evP, evL = syn(0.01, 0.02), syn(0.0, 0.0)
c = []
c.append(M.choose({"BU0TFS": False, "BU0TFD": False}, {"P": evP, "L": evL})[0] == "retained")
c.append(M.choose({"BU0TFS": True, "BU0TFD": False}, {"P": evP, "L": evL})[0] == "BU0TFS")
c.append(M.choose({"BU0TFS": True, "BU0TFD": True}, {"P": evP, "L": evL})[0] == "BU0TFD")
c.append(M.choose({"BU0TFS": True, "BU0TFD": True}, {"P": syn(0.01, 0.01 + 5e-5), "L": syn(0.03, 0.02)})[0] == "BU0TFS")
c.append(M.choose({"BU0TFS": True, "BU0TFD": True}, {"P": syn(0.01, 0.01), "L": syn(0.02, 0.02 + 5e-5)})[0] == "BU0TFS")
c.append(M.choose({"BU0TFS": True, "BU0TFD": True}, {"P": syn(0.01, 0.01), "L": syn(0.01, 0.03)})[0] == "BU0TFD")
E0 = tw_as_nb(EV["datasets"]["nus"]["P"], "BU0TFS")
E1 = copy.deepcopy(E0); E1["axes"]["object"]["precision_BU0TFS"][1] = None
r0, r1 = M.rule(E0, "BU0TFS"), M.rule(E1, "BU0TFS")
c.append(r1["not_established"] and not r1["pass"] and not M.admissible({"P": r1, "L": r0}))
res["C choice logic + NOT ESTABLISHED (7 cases)"] = all(c)
both = {"BU0TFS": True, "BU0TFD": True}
tieP = {"P": syn(0.01, 0.01), "L": syn(0.01, 0.03)}
res["C8 choose(): P tie -> L decides (BU0TFD); no 'ends' option (v1 tie-break kept)"] = (
    M.choose(both, tieP)[0] == "BU0TFD" and "ends" not in M.choose.__code__.co_varnames)
rp = {"P": r0, "L": r0}
rf = copy.deepcopy(r0); rf["R1"] = False; rf["pass"] = False
res["C9 status: admissible / not admissible / NOT ESTABLISHED"] = (
    M.status(rp) == ("admissible" if M.admissible(rp) else "not admissible") and M.status({"P": rf, "L": r0}) == "not admissible"
    and M.status({"P": r1, "L": r0}) == "NOT ESTABLISHED" and M.status({"P": r0, "L": r1}, ends=("P",)) != "NOT ESTABLISHED")
why = M.choose({"BU0TFS": False, "BU0TFD": False}, {"P": evP, "L": evL}, st={"BU0TFS": "not admissible", "BU0TFD": "NOT ESTABLISHED"})[1]
res["C10 retained reason names each neighbour status"] = ("BU0TFS: not admissible" in why and "BU0TFD: NOT ESTABLISHED" in why
                                                         and "optimum" not in why)
# C11 decide() wiring: both neighbours admissible (rule stubbed to pass), P tie, L differs -> main BU0TFD (via L), 'P only' BU0TFS
_rule = M.rule
M.rule = lambda E, nb: {"R1": True, "R2": True, "R3": True, "R4": True, "R5": True, "not_established": [], "pass": True, "failing": []}
try:
    dsyn = M.decide({ds: {"P": syn(0.01, 0.01), "L": syn(0.01, 0.03)} for ds in M.DS})
finally:
    M.rule = _rule
res["C11 decide(): main -> BU0TFD via L; 'P admission, P/L tie-break' -> BU0TFD via L; no 'P only' key"] = all(
    dsyn[ds]["choice"] == "BU0TFD" and dsyn[ds]["sensitivity"]["P admission, P/L tie-break"]["choice"] == "BU0TFD"
    and "P only" not in dsyn[ds]["sensitivity"]
    and dsyn[ds]["status"] == {"BU0TFS": "admissible", "BU0TFD": "admissible"} for ds in M.DS)

# ---- W (whole path, Flickr): reuse the v1 tree (no new scoring)
O = sys.argv[2]
wrc = {}
for ep in (9, 59):
    for s in (42, 43, 44):
        e3 = f"e{ep:03d}"
        need = [os.path.join(O, "score", "flickr", e3, f"flickr_TF_vs_BU0_s{s}.json"),
                os.path.join(O, "verify", "flickr", e3, f"score_s{s}_contract.json"),
                os.path.join(O, "pairs", "flickr", e3, f"flickr_pairs_s{s}.json")]
        wrc[(ep, s)] = 0 if all(os.path.isfile(x) for x in need) else 1
res["W0 v1 whole-path tree present (6 x score / contract / pairs)"] = all(v == 0 for v in wrc.values())
tab = json.load(open(os.path.join(TD, "stageTW/out/table/TABLE_TW.json")))
fake = {"window_bu0": tab["window_bu0"], "window_arm": {"BU0TFS": tab["window_arm"], "BU0TFD": tab["window_arm"]},
        "results": {nb: {end: tab["results"][end] for end in ("P", "L")} for nb in M.NBS}}
M.O = O
ev, problems = M.evidence(fake)
same = True
for end in ("P", "L"):
    T = EV["datasets"]["flickr"][end]
    for axis, a in ev["flickr"][end]["axes"].items():
        t = T["axes"][axis]
        for nb in M.NBS:
            same &= a[f"own_ap_marks_{nb}"] == t["own_ap_marks"]
            for q in ("own_ap", "own_minus_other", "precision", "E1", "U1"):
                same &= a[f"{q}_{nb}"] == t[f"{q}_BU0TW"] and a[f"{q}_BU0"] == t[f"{q}_BU0"]
    for nb in M.NBS:
        r = M.rule(ev["flickr"][end], nb)
        w = WR["datasets"]["flickr"][end]
        same &= all(r[k] == w[k] for k in ("R1", "R2", "R3", "R4", "R5", "pass", "failing")) and r["not_established"] == []
res["W1 Flickr evidence through the whole path = stored TW evidence; rule = window_rule_check flickr (both neighbours)"] = same
cc = M.bu0_cross_check({"flickr": ev["flickr"], "coco": {"P": {"axes": {}}, "L": {"axes": {}}}, "nus": {"P": {"axes": {}}, "L": {"axes": {}}}})
res["W2 BU0 cross-check Flickr: 0 mismatches"] = cc["compared"] == 2 * 3 * 3 * 4 and cc["mismatches"] == []
ne = all(ev[ds][end]["not_established"] for ds in ("coco", "nus") for end in ("P", "L"))
dec = M.decide(ev)
res["W3 absent COCO / NUS -> NOT ESTABLISHED, retained; Flickr decision retained"] = (ne and dec["coco"]["choice"] == "retained"
                                                                                   and dec["nus"]["choice"] == "retained" and dec["flickr"]["choice"] == "retained")
# ---- W4 support context (Flickr)
sc0 = json.load(open(os.path.join(O, "score", "flickr", "e009", "flickr_TF_vs_BU0_s42.json")))
cov = sc0["models"]["BU0_s42"]["coverage"]
w4 = True
for end in ("P", "L"):
    for axis, a in ev["flickr"][end]["axes"].items():
        sp = a.get("support") or {}
        w4 &= a.get("support_consistent") is True and sp.get("valid_queries") == a["n_query"] and sp.get("share_pairs") is not None
        if end == "P":
            w4 &= all(sp.get(q) == cov[axis][q] for q in ("coverage", "judged_exclusion_rate_mean", "queries_without_judged_gallery"))
res["W4 Flickr support context present, consistent across arms / seeds, = the score file coverage block"] = w4
# ---- W5 / W6 report rendering and P-only sensitivity
out = {"windows": {"BU0": fake["window_bu0"], **fake["window_arm"]}, "evidence": ev, "decision": dec,
       "response_curve_tw": M.tw_curve(), "bu0_cross_check": M.bu0_cross_check(ev)}
text = M.md(out)
open(os.path.join(SCR, "report_v2_preview.md"), "x").write(text)
need = ["judged-exclusion rate", "A-layer AP BU0 / S / D", "precision / E1 / U1", "Claim form: among the predeclared nearby windows",
        "Neighbour status: BU0TFS NOT ESTABLISHED; BU0TFD NOT ESTABLISHED", "Neighbour status: BU0TFS not admissible; BU0TFD not admissible",
        "'P admission, P/L tie-break' = admissibility from P alone", "not an optimized or certified optimum"]
res["W5 report renders support / A-layer / E1 / claim form / status (" + str(len(need)) + " strings)"] = all(x in text for x in need)
a3 = {nb: M.admissible(dec["flickr"]["rule"][nb], ends=("P",)) for nb in M.NBS}
res["W6 Flickr 'P admission, P/L tie-break' = choose(P admissibility) with the main tie-break"] = (
    dec["flickr"]["sensitivity"]["P admission, P/L tie-break"]["choice"] == M.choose(a3, ev["flickr"])[0])
for k, v in res.items():
    print(("OK   " if v else "FAIL ") + k)
print("v1 tree presence (0 = present):", wrc, "problems (expected: coco / nus absent):", len(problems))
print("ALL OK" if all(res.values()) else "NOT OK")
sys.exit(0 if all(res.values()) else 1)
