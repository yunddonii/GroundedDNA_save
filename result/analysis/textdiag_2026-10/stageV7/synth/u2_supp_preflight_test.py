"""Fixture test of run_u2_supp.sh preflight (2026-11-13, supervision supplement audit). Builds fake main-chain evidence in a temp dir and runs
the REAL runner in 'preflight' mode with U2SUPP_STATUS / U2SUPP_OV / U2SUPP_SMOKE_RECORD pointing at the fixtures; 'full' is exercised only
with a missing status (it must exit before any scorer). No model, data or real output is touched. Exit 0 only if every case behaves."""
import copy, hashlib, json, os, shlex, subprocess, sys, tempfile

V7 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); TD = os.path.dirname(V7); RUN = os.path.join(V7, "run_u2_supp.sh")
SCORERS = [os.path.join(V7, f) for f in ("near_supp.py", "dec_supp.py", "u2_supp_lib.py")] + [os.path.join(TD, f) for f in (
    "precheck/global_stratified.py", "a3_v2.py", "stageS2/a3_v2_v6c.py", "stageS2/a3_v2_v6o.py", "stageRA/slot_aware_projection.py",
    "stageRA/postbio_score.py", "stagePD/codon_word_decoding.py")] + ["/home/yschoi/gdna_textdiag/scripts/heldout_codon_decoding.py", "/home/yschoi/gdna_textdiag/model_siglip2.py"]
TAGS = ["td1_flickr_V6fK64apG0PSG1U2v2_s42", "td1_flickr_V6fK64apG0PSU2Tv2SMK_s42", "td1_flickr_V6fK64apG0PSU2TPv2SMK_s42"] + \
       [f"td1_coco_V6c1fK64apG0PSLT10W15{a}v2_N44_s42" for a in ("U2T", "U2TP")] + [f"td1_nus_V6fK64apG0PS{a}v2_N9_s42" for a in ("U2T", "U2TP")] + \
       [f"td1_flickr_V6fK64apG0PS{a}v2_N9_s42" for a in ("U2T", "U2TP")]
GOOD = {"status": "rc=0\nseconds=1\nend=x\n", "gates_ok": {"checks": {"a": True, "b": True}}, "cells": {t: 0 for t in TAGS},
        "summary": {"positive_controls": {"x": True}, "groups": {}, "verdict": {}, "candidate": None}, "md": "# ok\n",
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


def case(name, mutate, want_rc, needle, mode="preflight"):
    c = copy.deepcopy(GOOD); mutate(c)
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, **build(d, c))
        p = subprocess.run(["bash", RUN, mode], env=env, capture_output=True, text=True, timeout=300)
        out = p.stdout + p.stderr
        launched = os.path.exists(os.path.join(env["U2SUPP_OV"], "u2", "jobs_supp.txt"))
    good = p.returncode == want_rc and needle in out and not launched
    print(f"[{'PASS' if good else 'FAIL'}] {name}: rc {p.returncode} (want {want_rc}); '{needle}' {'found' if needle in out else 'MISSING'}; jobs file {launched}")
    if not good:
        print("   output:", out.strip()[-400:])
    return good


def setk(k, v):
    return lambda c: c.__setitem__(k, v)


ok = True
ok &= case("all evidence present -> pass", lambda c: None, 0, "preflight PASS")
ok &= case("status missing (running / killed)", setk("status", None), 1, "status")
ok &= case("status rc=1", setk("status", "rc=1\n"), 1, "not rc=0")
ok &= case("gates_ok missing", setk("gates_ok", None), 1, "gates_ok.json")
ok &= case("gates_ok with a failed check", setk("gates_ok", {"checks": {"a": True, "b": False}}), 1, "failed check")
ok &= case("one cell missing", lambda c: c["cells"].pop(TAGS[-1]), 1, TAGS[-1])
ok &= case("one cell rc 1", lambda c: c["cells"].__setitem__(TAGS[4], 1), 1, TAGS[4])
ok &= case("main summary missing", setk("summary", None), 1, "summary_u2.json")
ok &= case("main positive control failed", lambda c: c["summary"]["positive_controls"].__setitem__("x", False), 1, "positive control")
ok &= case("SUMMARY_U2.md INCOMPLETE", setk("md", "INCOMPLETE: no reading\n"), 1, "INCOMPLETE")
ok &= case("smoke record missing", setk("record", None), 1, "rec.json")
ok &= case("smoke record not a pass", lambda c: c["record"].__setitem__("result", "fail"), 1, "not a pass")
ok &= case("smoke record hash mismatch", lambda c: c["record"]["scorer_sha256"].__setitem__(os.path.realpath(SCORERS[0]), "0" * 64), 1, "hashes differ")
ok &= case("main screen FAIL verdict is not a process failure", lambda c: c["summary"].__setitem__("verdict", {"U2T": {"state": "FAIL"}}), 0, "preflight PASS")
ok &= case("full mode with status missing exits before any scorer", setk("status", None), 1, "no scorer launched", mode="full")
print("PREFLIGHT TEST", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
