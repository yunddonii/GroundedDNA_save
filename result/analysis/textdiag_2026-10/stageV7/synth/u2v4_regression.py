"""Whole-path regression for summarize_u2v4.py (2026-11-16): the REAL summary() and check_smoke() of the summariser given as argv[1], on
synthetic readings inside temporary directories (the reader stubs are those of synth/u2v3_regression.py). No real run, cache, checkpoint
or reading is touched; the one real file read is the stored CURRENT Flickr hash-0 decoding file (read-only, for the smoke-check fixture).
Summary  VA U2T complete and passing -> exit 0, U2T PASS, U2TP NOT RUN, candidate U2T, no gates_ok.json needed, no reader call for U2TP,
            the v4 gate note is in the text and no v3 admission wording is left
         VB U2T without an E1 gain -> FAIL, no candidate
         VC U2T passes (a)-(d) and the mAP floor but final usage is 10 / 40 / 40 / 40 -> pre-registered verdict FAIL; reported split: usage floor
            FAIL on every dataset, 'without the usage floor' PASS (reported only), candidate stays None
         VD a reading directory exists for U2TP -> INCOMPLETE (exit 1), wording 'not run'
         VE a U2T reading is missing -> INCOMPLETE (exit 1)
         VF harm untestable -> NOT ESTABLISHED, no candidate
         VH low usage AND mAP below the floor -> reported 'without the usage floor' is FAIL too
Smoke    KA no outputs -> exit 1, no smoke_ok.json     KB good stub readings -> exit 0, smoke_ok.json written
         KC CURRENT mAP differs from the recorded value -> exit 1     KD U2ST usage differs from the v3 gate value -> exit 1
Usage: u2v4_regression.py SUMMARIZER_V4.py     exit 0 only if every expectation holds."""
import contextlib, importlib.machinery, importlib.util, io, json, os, sys, tempfile

_ld = importlib.machinery.SourceFileLoader("S4", sys.argv[1]); S = importlib.util.module_from_spec(importlib.util.spec_from_loader(_ld.name, _ld)); _ld.exec_module(S)
S3 = S.S3; B = S.B; ok = True
REAL_JL = B.jl


def expect(name, cond):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name)


def quiet(f):
    with contextlib.redirect_stdout(io.StringIO()):
        return f()


def readings(cur_count=500, miss_near=None, t_e1=.30, used=(40, 40, 40, 40), t_map=.70):
    called = []

    def near(arm, g, s):
        called.append(arm)
        if arm == miss_near:
            return None
        e1 = .20 if arm == "CURRENT" else t_e1
        cnt = cur_count if arm == "CURRENT" else 10 ** 4
        return {i: {"axis": f"ax{i}", "E1": e1 + .001 * (s - 42), "N1": .60, "U1": .02, "U1_count": cnt, "share_pairs": 1000, "pairs": 10 ** 6, "bd": {}} for i in range(4)}

    def coll(arm, g, s):
        called.append(arm)
        return {"U_over_N": .5, "pair_collision": 1e-3, "unrelated_pair_collision": .010, "unrelated_colliding_pairs": cur_count if arm == "CURRENT" else 10 ** 4}

    B.near = near; B.coll = coll
    B.dec = lambda arm, g, s: (called.append(arm), {"AP": [.5] * 4, "cov": [.9] * 4, "raw": {}})[1]
    B.mid = lambda arm, g, s: (called.append(arm), .70 if arm == "CURRENT" else t_map)[1]
    B.s4 = lambda arm, g, s: (called.append(arm), .30)[1]
    S3.usage = lambda g, arms: (called.extend(arms), {a: {"slots": {str(m): {"used": used[m - 1], "perplexity": 20.0} for m in range(1, 5)}} for a in arms})[1]
    B.positive_controls = lambda: {"synthetic readings (regression)": True}
    return called


def summ(name, dirty=None, **kw):
    called = readings(**kw)
    with tempfile.TemporaryDirectory() as d:
        S.OUT4 = d
        if dirty:
            os.makedirs(os.path.join(d, dirty, "near"))
        rc = quiet(S.summary)
        gate_file = os.path.exists(os.path.join(d, "gates_ok.json"))
        md = open(os.path.join(d, "SUMMARY_U2.md")).read() if os.path.isfile(os.path.join(d, "SUMMARY_U2.md")) else None
        js = json.load(open(os.path.join(d, "summary_u2.json"))) if os.path.isfile(os.path.join(d, "summary_u2.json")) else None
    st = {a: js["verdict"][a]["state"] for a in S3.ARMS} if js else None
    print(f"case {name}: rc {rc} states {st} candidate {js['candidate'] if js else None}")
    return rc, st, js, md, set(called), gate_file


rc, st, js, md, c, gf = summ("VA")
expect("VA U2T passes without any gates_ok.json; U2TP is NOT RUN, never PASS", rc == 0 and st == {"U2T": "PASS", "U2TP": "NOT RUN"} and js["verdict"]["U2TP"]["pass"] is False
       and js["candidate"] == "U2T" and not gf and js["run_arms"] == ["U2T"] and js["not_run"] == ["U2TP"] and js["version"] == "v4")
expect("VA no reader is called for U2TP and no reading of it is in the json", "U2TP" not in c and all("U2TP" not in js["groups"][g]["arms"] for g in S.GROUPS))
expect("VA text: v4 gate note present, U2TP NOT RUN, no v3 admission wording, 'post hoc' stated", S.GATE_NOTE in md and "- U2TP: NOT RUN" in md and "admitted" not in md.lower()
       and "post-hoc" in md and "| not run |" in md and "admitted" not in json.dumps(js).lower())
expect("VA reported split: usage and mAP floors ok, state without the usage floor PASS", js["reported_floor_split"]["U2T"]["state_without_usage_floor"] == "PASS"
       and all(v["usage_floor_ok"] and v["mAP_floor_ok"] for v in js["reported_floor_split"]["U2T"]["per_dataset"].values()) and "Reported only (v4)" in md)
rc, st, js, md, c, gf = summ("VB", t_e1=.20)
expect("VB no E1 gain -> FAIL, no candidate", rc == 0 and st == {"U2T": "FAIL", "U2TP": "NOT RUN"} and js["candidate"] is None
       and js["reported_floor_split"]["U2T"]["state_without_usage_floor"] == "FAIL")
rc, st, js, md, c, gf = summ("VC", used=(10, 40, 40, 40))
rep = js["reported_floor_split"]["U2T"] if js else None
expect("VC low final usage -> pre-registered verdict FAIL, no candidate", rc == 0 and st == {"U2T": "FAIL", "U2TP": "NOT RUN"} and js["candidate"] is None)
expect("VC reported split: usage floor FAIL everywhere, mAP floor ok, 'without the usage floor' PASS and labelled reported", rep["state_without_usage_floor"] == "PASS"
       and all(v["usage_floor_ok"] is False and v["mAP_floor_ok"] is True and v["used"] == [10, 40, 40, 40] for v in rep["per_dataset"].values())
       and "not the pre-registered verdict" in md and "10 / 40 / 40 / 40" in md)
rc, st, js, md, c, gf = summ("VD", dirty="U2TP")
expect("VD outputs for the arm that was not run -> INCOMPLETE", rc == 1 and js is None and md is not None and "INCOMPLETE" in md and "not run" in md and "admitted" not in md.lower())
rc, st, js, md, c, gf = summ("VE", miss_near="U2T")
expect("VE a missing U2T reading -> INCOMPLETE", rc == 1 and js is None and "INCOMPLETE" in md and "Missing" in md)
rc, st, js, md, c, gf = summ("VF", cur_count=10)
expect("VF harm untestable -> NOT ESTABLISHED, no candidate", rc == 0 and st == {"U2T": "NOT ESTABLISHED", "U2TP": "NOT RUN"} and js["candidate"] is None)
rc, st, js, md, c, gf = summ("VH", used=(10, 40, 40, 40), t_map=.60)
expect("VH low usage and mAP below the floor -> the reported state without the usage floor is FAIL", rc == 0 and st["U2T"] == "FAIL"
       and js["reported_floor_split"]["U2T"]["state_without_usage_floor"] == "FAIL" and all(v["mAP_floor_ok"] is False for v in js["reported_floor_split"]["U2T"]["per_dataset"].values()))

# ------------------------------------------------------------------ smoke-check fixtures
STORED = REAL_JL(os.path.join(B.TD, "stageV6/fixed_sgp_lr05/out/hs0/B0/decoding/flickr25k_base_s42.json"))
expect("stored CURRENT Flickr hash-0 decoding file is readable", bool(STORED))


def smoke(name, cur_map=.7425, used=(7, 12, 6, 14), stub=True):
    if stub:
        near = lambda arm, g, s: {i: {"E1": .2, "N1": .6, "U1": .02} for i in range(4)}
        B.near = near; B.mid = lambda arm, g, s: cur_map if arm == "CURRENT" else .5
        B.coll = lambda arm, g, s: {"U_over_N": .536, "pair_collision": 1.96e-3, "unrelated_pair_collision": 1.50e-4}
        B.dec = lambda arm, g, s: {"AP": [.5] * 4, "cov": [.9] * 4, "raw": STORED}
        B.s4 = lambda arm, g, s: .3
        S3.usage = lambda g, arms: {a: {"rows": 1000, "rigid_local": True, "u2_meta": {"sphere_local": True}, "slots": {str(m): {"used": used[m - 1]} for m in range(1, 5)}} for a in arms}
    with tempfile.TemporaryDirectory() as d:
        S.SMOKE = d; rc = quiet(S.check_smoke); wrote = os.path.isfile(os.path.join(d, "smoke_ok.json"))
    print(f"case {name}: rc {rc} smoke_ok {'written' if wrote else 'absent'}"); return rc, wrote


# KA: a fresh load of the summariser (real readers, no stub) on an empty directory
_ld2 = importlib.machinery.SourceFileLoader("S4b", sys.argv[1]); S_real = importlib.util.module_from_spec(importlib.util.spec_from_loader(_ld2.name, _ld2)); _ld2.exec_module(S_real)
with tempfile.TemporaryDirectory() as d:
    S_real.SMOKE = d; rc = quiet(S_real.check_smoke); wrote = os.path.isfile(os.path.join(d, "smoke_ok.json"))
print(f"case KA: rc {rc} smoke_ok {'written' if wrote else 'absent'}")
expect("KA empty smoke directory (real readers) -> exit 1, nothing written", rc == 1 and not wrote)
rc, wrote = smoke("KB"); expect("KB good readings -> exit 0, smoke_ok.json written", rc == 0 and wrote)
rc, wrote = smoke("KC", cur_map=.7000); expect("KC CURRENT mAP not the recorded value -> exit 1", rc == 1 and not wrote)
rc, wrote = smoke("KD", used=(41, 32, 31, 48)); expect("KD usage of another arm (not the v3 U2ST gate value) -> exit 1", rc == 1 and not wrote)
print("REGRESSION", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
