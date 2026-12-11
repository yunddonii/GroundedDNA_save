"""Whole-path regression for summarize_u2.summary() (2026-11-13, supervision audit_u2_gate_followup_20261113, 3861782b).
Runs the REAL summary() of the summarizer given as argv[1] with its readers replaced by in-memory synthetic readings and its output
directory replaced by a temporary directory (no real file is read or written). Four cases; exit 0 only if every expectation holds.
  A  supervision counterexample: every CURRENT harm numerator = 10 (U1 per axis and no-label), arms otherwise pass
     -> both arms NOT ESTABLISHED, no candidate, the markdown says so
  B  counts >= 50, both arms pass, harm ok -> both PASS, candidate U2TP (design preference)
  C  counts = 10, U2TP also has a clear N1 drop -> U2TP FAIL (a real failure wins over 'not established'), U2T NOT ESTABLISHED, no candidate
  D  counts >= 50, U2TP no-label ratio 1.9 vs CURRENT -> U2T PASS, U2TP FAIL, candidate U2T
Usage: u2_summary_regression.py SUMMARIZER.py"""
import importlib.util, os, sys, tempfile

import importlib.machinery
spec = importlib.util.spec_from_loader("S", importlib.machinery.SourceFileLoader("S", sys.argv[1]))   # any file name (pre-fix snapshots too)
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)


def readings(cur_count, tp_n1_drop=0.0, tp_nolabel=None):
    def near(arm, g, s):
        e1 = .20 if arm == "CURRENT" else .30
        n1 = .60 - (tp_n1_drop if arm == "U2TP" else 0.0)
        cnt = cur_count if arm == "CURRENT" else 10 ** 4
        return {i: {"axis": f"ax{i}", "E1": e1 + .001 * (s - 42), "N1": n1, "U1": .02, "U1_count": cnt, "share_pairs": 1000, "pairs": 10 ** 6, "bd": {}} for i in range(4)}

    def coll(arm, g, s):
        r = .010 if arm != "U2TP" or tp_nolabel is None else tp_nolabel
        return {"U_over_N": .5, "pair_collision": 1e-3, "unrelated_pair_collision": r, "unrelated_colliding_pairs": cur_count if arm == "CURRENT" else 10 ** 4}

    S.near = near; S.coll = coll
    S.dec = lambda arm, g, s: {"AP": [.5] * 4, "cov": [.9] * 4, "raw": {}}
    S.mid = lambda arm, g, s: .70
    S.s4 = lambda arm, g, s: .30
    S.usage = lambda g: {a: {"slots": {str(m): {"used": 40, "perplexity": 20.0} for m in range(1, 5)}} for a in S.ARMS}
    S.positive_controls = lambda: {"synthetic readings (regression)": True}


def run(case, **kw):
    readings(**kw)
    with tempfile.TemporaryDirectory() as d:
        S.OUT = d
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            rc = S.summary()
        md = open(os.path.join(d, "SUMMARY_U2.md")).read()
        import json
        js = json.load(open(os.path.join(d, "summary_u2.json")))
    states = {a: js["verdict"][a].get("state", "PASS" if js["verdict"][a]["pass"] else "FAIL") for a in S.ARMS}
    print(f"case {case}: rc {rc} states {states} candidate {js['candidate']}")
    return rc, states, js, md


ok = True
rc, st, js, md = run("A", cur_count=10)
ok &= rc == 0 and st == {"U2T": "NOT ESTABLISHED", "U2TP": "NOT ESTABLISHED"} and js["candidate"] is None and "NOT ESTABLISHED" in md and "Candidate: none (no arm has a verified PASS; NOT ESTABLISHED: U2T, U2TP" in md and "screen PASS" not in md
rc, st, js, md = run("B", cur_count=500)
ok &= rc == 0 and st == {"U2T": "PASS", "U2TP": "PASS"} and js["candidate"] == "U2TP" and all(k in js["groups"][g]["arms"][a] for g in S.GROUPS for a in S.ARMS for k in ("d_U1_ratio", "d_nolabel_ratio", "d_harm_state"))
rc, st, js, md = run("C", cur_count=10, tp_n1_drop=.10)
ok &= rc == 0 and st == {"U2T": "NOT ESTABLISHED", "U2TP": "FAIL"} and js["candidate"] is None
rc, st, js, md = run("D", cur_count=500, tp_nolabel=.019)
ok &= rc == 0 and st == {"U2T": "PASS", "U2TP": "FAIL"} and js["candidate"] == "U2T"
print("REGRESSION", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
