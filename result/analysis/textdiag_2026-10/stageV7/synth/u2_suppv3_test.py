"""Tests of the v3 (armwise) supplement (2026-11-14): the REAL summarize_u2_suppv3.main() on in-memory readings, and the REAL
run_u2_suppv3.sh preflight / full on fixture directories (env overrides U2SUPP_STATUS / U2SUPP_OV / U2SUPP_SMOKE_RECORD). No model, data,
checkpoint or real output is touched. Exit 0 only if every expectation holds.
Summary  A both admitted, large counts -> PASS / PASS, candidate U2TP          B only U2TP admitted -> U2T NOT ADMITTED (never PASS), candidate U2TP,
         C only U2TP admitted, CURRENT coverage 30 (< 50) -> NOT ESTABLISHED       no reader call for U2T, label / original_r2_verified false
         D only U2TP admitted, known-U1 count 10 -> NOT ESTABLISHED             E only U2TP admitted, no E1 gain -> FAIL, no candidate
         F only U2TP admitted, a reading missing -> INCOMPLETE                  G supplement outputs exist for the non-admitted arm -> INCOMPLETE
         H no gates_ok.json -> exit 1, nothing read or written                  I a failed positive control -> INCOMPLETE
         J only U2T admitted and passing -> candidate U2T, U2TP NOT ADMITTED
Usage: u2_suppv3_test.py [SUMMARIZER_SUPP_V3.py [RUNNER.sh]]   (defaults: the files next to this directory; other paths are for mutated copies)"""
import contextlib, copy, hashlib, importlib.machinery, importlib.util, io, json, os, subprocess, sys, tempfile

V7 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); TD = os.path.dirname(V7)
SUMM = sys.argv[1] if len(sys.argv) > 1 else os.path.join(V7, "summarize_u2_suppv3.py")
RUN = sys.argv[2] if len(sys.argv) > 2 else os.path.join(V7, "run_u2_suppv3.sh")
ld = importlib.machinery.SourceFileLoader("SP3", SUMM); S = importlib.util.module_from_spec(importlib.util.spec_from_loader("SP3", ld)); ld.exec_module(S)
B, P, S3 = S.B, S.P, S.S3; ok = True


def expect(name, cond):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name)


def gates_ok(adm):
    return {"version": "v3", "rule": "armwise", "common": {"synthetic": True}, "common_ok": True, "admitted": adm,
            "arms": {a: {"usage_ok": a in adm, "admitted": a in adm} for a in S.ARMS}}


def install(cur_u1_count=10 ** 4, cur_cov=200, arm_e1=.30, miss=None, control_ok=True):
    called = []

    def near(arm, g, s):
        called.append(arm)
        return {i: {"E1": (.20 if arm == "CURRENT" else arm_e1) + .001 * (s - 42), "N1": .6, "U1": .02, "U1_count": 10 ** 4} for i in range(4)}

    def s1(arm, g, s):
        called.append(arm)
        if miss == (arm, "s1"):
            return None
        return {i: {"U1k": .02, "U1k_count": cur_u1_count if arm == "CURRENT" else 10 ** 4, "known_nonshare_pairs": 10 ** 5, "all_pairs": {}, "known_rows": 900, "rows": 1000} for i in range(4)}

    def s2(arm, g, s):
        called.append(arm); n = cur_cov if arm == "CURRENT" else 200
        return [{"covered": n, "coverage": .5, "precision": .6, "hits": int(.6 * n), "n_known": 400, "n_total": 500} for _ in range(4)]

    B.near = near; P.s1 = s1; P.s2 = s2
    B.coll = lambda arm, g, s: (called.append(arm), {"unrelated_pair_collision": 1e-4, "unrelated_colliding_pairs": 10 ** 3})[1]
    B.mid = lambda arm, g, s: (called.append(arm), .7)[1]
    S3.usage = lambda g, arms: (called.extend(arms), {a: {"slots": {str(m): {"used": 40} for m in range(1, 5)}} for a in arms})[1]
    S.controls = lambda arms: (called.extend(arms), {"synthetic (in memory)": control_ok})[1]
    return called


def run(name, adm, write_gate=True, dirty=None, **kw):
    called = install(**kw)
    with tempfile.TemporaryDirectory() as d:
        B.OUT = d
        if write_gate:
            json.dump(gates_ok(adm), open(os.path.join(d, "gates_ok.json"), "w"))
        if dirty:
            os.makedirs(os.path.join(d, dirty[0], dirty[1]))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc, out = S.main(write=True)
        md = open(os.path.join(d, "SUMMARY_U2_SUPP.md")).read() if os.path.isfile(os.path.join(d, "SUMMARY_U2_SUPP.md")) else None
        js = os.path.isfile(os.path.join(d, "summary_u2_supp.json"))
    st = {a: out["verdict"][a]["state"] for a in S.ARMS} if out else None
    print(f"case {name}: rc {rc} states {st} candidate {out['candidate'] if out else None}")
    return rc, st, out, md, js, set(called)


rc, st, out, md, js, c = run("A", ["U2T", "U2TP"])
expect("A both admitted and passing -> candidate U2TP", rc == 0 and st == {"U2T": "PASS", "U2TP": "PASS"} and out["candidate"] == "U2TP" and js)
rc, st, out, md, js, c = run("B", ["U2TP"])
expect("B absent arm NOT ADMITTED, never PASS; candidate = the admitted passing arm", rc == 0 and st == {"U2T": "NOT ADMITTED", "U2TP": "PASS"} and out["candidate"] == "U2TP"
       and out["not_admitted"] == ["U2T"] and "U2T: NOT ADMITTED" in md and "was not admitted" in out["candidate_reason"])
expect("B no reader is called for the absent arm; no item of it in the json", "U2T" not in c and all("U2T" not in out["groups"][g]["arms"] for g in S.GROUPS))
expect("B label kept: r2-aligned supplement with deviations, original_r2_verified false", out["original_r2_verified"] is False and len(out["deviations"]) == 4
       and out["label"] == "r2-aligned semantic supplement with declared deviations" and "not a verified original-r2 contribution" in md)
rc, st, out, md, js, c = run("C", ["U2TP"], cur_cov=30)
expect("C decoder precision untestable -> NOT ESTABLISHED, no candidate", rc == 0 and st == {"U2T": "NOT ADMITTED", "U2TP": "NOT ESTABLISHED"} and out["candidate"] is None)
rc, st, out, md, js, c = run("D", ["U2TP"], cur_u1_count=10)
expect("D known-only U1 untestable -> NOT ESTABLISHED, no candidate", rc == 0 and st == {"U2T": "NOT ADMITTED", "U2TP": "NOT ESTABLISHED"} and out["candidate"] is None)
rc, st, out, md, js, c = run("E", ["U2TP"], arm_e1=.20)
expect("E no E1 gain -> FAIL, no candidate", rc == 0 and st == {"U2T": "NOT ADMITTED", "U2TP": "FAIL"} and out["candidate"] is None)
rc, st, out, md, js, c = run("F", ["U2TP"], miss=("U2TP", "s1"))
expect("F a missing reading of an admitted arm -> INCOMPLETE", rc == 1 and out is None and not js and "INCOMPLETE" in md and "Missing" in md)
rc, st, out, md, js, c = run("G", ["U2TP"], dirty=("U2T", "near_supp"))
expect("G supplement outputs of a non-admitted arm -> INCOMPLETE", rc == 1 and out is None and not js and "INCOMPLETE" in md and "not admitted" in md)
rc, st, out, md, js, c = run("H", ["U2TP"], write_gate=False)
expect("H no gates_ok.json -> exit 1, nothing read or written", rc == 1 and out is None and md is None and not js and not c)
rc, st, out, md, js, c = run("I", ["U2TP"], control_ok=False)
expect("I a failed positive control -> INCOMPLETE", rc == 1 and out is None and not js and "INCOMPLETE" in md)
rc, st, out, md, js, c = run("J", ["U2T"])
expect("J only U2T admitted and passing -> candidate U2T, U2TP NOT ADMITTED, no reader call for U2TP", rc == 0 and st == {"U2T": "PASS", "U2TP": "NOT ADMITTED"} and out["candidate"] == "U2T" and "U2TP" not in c)

# ------------------------------------------------------------------ preflight / full on fixture directories
SCORERS = [os.path.join(V7, f) for f in ("near_supp.py", "dec_supp.py", "u2_supp_lib.py")] + [os.path.join(TD, f) for f in (
    "precheck/global_stratified.py", "a3_v2.py", "stageS2/a3_v2_v6c.py", "stageS2/a3_v2_v6o.py", "stageRA/slot_aware_projection.py",
    "stageRA/postbio_score.py", "stagePD/codon_word_decoding.py")] + ["/home/yschoi/gdna_textdiag/scripts/heldout_codon_decoding.py", "/home/yschoi/gdna_textdiag/model_siglip2.py"]
G1, SMK = "td1_flickr_V6fK64apG0PSG1U2v3_s42", [f"td1_flickr_V6fK64apG0PS{a}v3SMK_s42" for a in ("U2T", "U2TP")]
CELLS = {a: [f"td1_coco_V6c1fK64apG0PSLT10W15{a}v3_N44_s42", f"td1_nus_V6fK64apG0PS{a}v3_N9_s42", f"td1_flickr_V6fK64apG0PS{a}v3_N9_s42"] for a in ("U2T", "U2TP")}


def good(adm):
    return {"status": "rc=0\nseconds=1\nend=x\n", "gates_ok": gates_ok(adm), "cells": {t: 0 for t in [G1] + SMK + [t for a in adm for t in CELLS[a]]},
            "summary": {"version": "v3", "admitted": adm, "positive_controls": {"x": True}, "groups": {}, "verdict": {}, "candidate": None}, "md": "# ok\n",
            "record": {"result": "pass", "scorer_sha256": {os.path.realpath(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in SCORERS}}}


def build(d, c):
    ov = os.path.join(d, "ov"); os.makedirs(os.path.join(ov, "u2"), exist_ok=True)
    if c["status"] is not None:
        open(os.path.join(d, "status"), "w").write(c["status"])
    if c["gates_ok"] is not None:
        json.dump(c["gates_ok"], open(os.path.join(ov, "gates_ok.json"), "w"))
    open(os.path.join(ov, "u2", "cells.txt"), "w").write("".join(f"{r}|{t}\n" for t, r in c["cells"].items()))
    if c["summary"] is not None:
        json.dump(c["summary"], open(os.path.join(ov, "summary_u2.json"), "w"))
    if c["md"] is not None:
        open(os.path.join(ov, "SUMMARY_U2.md"), "w").write(c["md"])
    if c["record"] is not None:
        json.dump(c["record"], open(os.path.join(d, "rec.json"), "w"))
    return {"U2SUPP_STATUS": os.path.join(d, "status"), "U2SUPP_OV": ov, "U2SUPP_SMOKE_RECORD": os.path.join(d, "rec.json")}


def case(name, adm, mutate, want_rc, needle, mode="preflight"):
    c = copy.deepcopy(good(adm)); mutate(c)
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, **build(d, c))
        p = subprocess.run(["bash", RUN, mode], env=env, capture_output=True, text=True, timeout=300)
        o = p.stdout + p.stderr
        launched = os.path.exists(os.path.join(env["U2SUPP_OV"], "u2", "jobs_supp.txt"))
    g = p.returncode == want_rc and needle in o and not launched
    expect(f"preflight: {name}: rc {p.returncode} (want {want_rc}); '{needle}' {'found' if needle in o else 'MISSING'}; jobs file {launched}", g)
    if not g:
        print("   output:", o.strip()[-400:])


def setk(k, v):
    return lambda c: c.__setitem__(k, v)


BOTH, TP = ["U2T", "U2TP"], ["U2TP"]
case("both arms admitted, all evidence -> pass", BOTH, lambda c: None, 0, "preflight PASS")
case("only U2TP admitted, its three cells -> pass", TP, lambda c: None, 0, "admitted ['U2TP']")
case("status missing (running / killed)", TP, setk("status", None), 1, "status")
case("status rc=1", TP, setk("status", "rc=1\n"), 1, "not rc=0")
case("gates_ok missing", TP, setk("gates_ok", None), 1, "gates_ok.json")
case("v2-style gates_ok (checks only) is refused", TP, setk("gates_ok", {"checks": {"a": True}}), 1, "not a valid armwise v3 gate")
case("gates_ok with a false common check is refused", TP, lambda c: c["gates_ok"]["common"].__setitem__("synthetic", False), 1, "not a valid armwise v3 gate")
case("an admitted arm's cell missing", TP, lambda c: c["cells"].pop(CELLS["U2TP"][0]), 1, CELLS["U2TP"][0])
case("an admitted arm's cell rc 1", TP, lambda c: c["cells"].__setitem__(CELLS["U2TP"][1], 1), 1, CELLS["U2TP"][1])
case("a cell of the non-admitted arm is present", TP, lambda c: c["cells"].__setitem__(CELLS["U2T"][2], 0), 1, "not admitted")
case("main summary missing", TP, setk("summary", None), 1, "summary_u2.json")
case("main summary admitted list differs from the gate", TP, lambda c: c["summary"].__setitem__("admitted", BOTH), 1, "differs from the gate")
case("main summary without the v3 marker", TP, lambda c: c["summary"].pop("version"), 1, "not v3")
case("main positive control failed", TP, lambda c: c["summary"]["positive_controls"].__setitem__("x", False), 1, "positive control")
case("SUMMARY_U2.md INCOMPLETE", TP, setk("md", "INCOMPLETE: no reading\n"), 1, "INCOMPLETE")
case("smoke record missing", TP, setk("record", None), 1, "rec.json")
case("smoke record not a pass", TP, lambda c: c["record"].__setitem__("result", "fail"), 1, "not a pass")
case("smoke record hash mismatch (model file)", TP, lambda c: c["record"]["scorer_sha256"].__setitem__(os.path.realpath(SCORERS[-1]), "0" * 64), 1, "hashes differ")
case("main screen FAIL verdict is not a process failure", TP, lambda c: c["summary"].__setitem__("verdict", {"U2TP": {"state": "FAIL"}}), 0, "preflight PASS")
case("full mode with status missing exits before any scorer", TP, setk("status", None), 1, "no scorer launched", mode="full")
print("SUPP V3 TEST", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
