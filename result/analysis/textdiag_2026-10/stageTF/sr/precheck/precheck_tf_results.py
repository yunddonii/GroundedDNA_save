"""Precheck of tf_results.py (PREREGISTRATION_TF.md section 6). Outputs only under the scratch directory argv[1]. No training, no extraction.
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

# ---- W (whole path, Flickr)
O = os.path.join(SCR, "out")
env = dict(os.environ, OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
env.pop("PYTHONPATH", None)
pins = os.path.join(SCR, "pins.json")
SRf = ["sr_score_v22.py", "sr_axes_v22.py", "sr_contract_v22.py", "sr_score.py", "sr_axes.py", "sr_data.py", "sr_metrics.py"]
json.dump({"sources": {os.path.join(TD, "stageSR", f): hashlib.sha256(open(os.path.join(TD, "stageSR", f), "rb").read()).hexdigest() for f in SRf}},
          open(pins, "x"))
procs, wrc = [], {}
for ep in (9, 59):
    for s in (42, 43, 44):
        e3 = f"e{ep:03d}"
        cd = os.path.join(TD, "stageTW/sr/out/codes/flickr", e3)
        c3 = [f"BU0TFS_s{s}={cd}/BU0TW_flickr_s{s}.npz", f"BU0TFD_s{s}={cd}/BU0TW_flickr_s{s}.npz", f"BU0_s{s}={cd}/BU0_flickr_s{s}.npz"]
        for d in ("score", "pairs", "verify"):
            os.makedirs(os.path.join(O, d, "flickr", e3), exist_ok=True)
        o = os.path.join(O, "score", "flickr", e3, f"flickr_TF_vs_BU0_s{s}.json")
        cmd = (f"timeout 2400 {SAND} {PY} -I -B {TD}/stageSR/sr_score_v22.py --dataset flickr " + " ".join(f"--codes {x}" for x in c3)
               + f" --baseline BU0_s{s} --out {o} > {o[:-5]}.log 2>&1 && "
               + f"{PY} -I {SRD}/tf_sr_check.py contract {pins} {o} score flickr BU0_s{s} {O}/verify/flickr/{e3}/score_s{s}_contract.json "
               + " ".join(c3) + f" >> {o[:-5]}.log 2>&1 && "
               + f"timeout 1800 {SAND} {PY} -I -B {SRD}/tf_pairs.py --dataset flickr --score {o} " + " ".join(f"--codes {x}" for x in c3)
               + f" --out {O}/pairs/flickr/{e3}/flickr_pairs_s{s}.json > {O}/pairs/flickr/{e3}/flickr_pairs_s{s}.log 2>&1")
        procs.append(((ep, s), subprocess.Popen(["bash", "-c", cmd], env=env)))
for k, p in procs:
    wrc[k] = p.wait(timeout=5400)
res["W0 6 whole-path chains (score -> contract -> pairs) rc 0"] = all(v == 0 for v in wrc.values())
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
for k, v in res.items():
    print(("OK   " if v else "FAIL ") + k)
print("whole-path rc:", wrc, "problems (expected: coco / nus absent):", len(problems))
print("ALL OK" if all(res.values()) else "NOT OK")
sys.exit(0 if all(res.values()) else 1)
