"""Replay summarize_pcs.py on real completed outputs (2026-11-05): the original PCM1 scorer outputs stand in for the scaled arm in a temp dir. The screen must equal the stored PCM1 verdict and every scale difference must be zero; a broken input must give INCOMPLETE. No scorer, model or training."""
import contextlib, importlib.util, io, json, os, shutil, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); PM = os.path.join(os.path.dirname(HERE), "stagePCM")
s = importlib.util.spec_from_file_location("summarize_pcs", os.path.join(HERE, "summarize_pcs.py")); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
fails = []; tmp = tempfile.mkdtemp(); stored = json.load(open(os.path.join(PM, "summary_pcm.json")))
def ok(n, c, note=""):
    print(f"{'ok  ' if c else 'FAIL'} {n} {note}"); (c) or fails.append(n)
shutil.copytree(os.path.join(PM, "out", "PCM1"), os.path.join(tmp, "PCS1")); M.S.OUT = tmp; M.OUT = tmp; M.HERE = tmp; M.S.cell_rc0 = lambda t: True; M.S.run_dir = lambda t: None
M.S.TAG = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15PCM1_N44_s42", "nus_base": "td1_nus_V6fK64apG0PSPCM1_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PSPCM1_N9_s42"}; M.TAG = M.S.TAG
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        M.main()
except SystemExit as e:
    ok("complete on real outputs (exit 0)", e.code == 0, str(e.code))
out = json.load(open(os.path.join(tmp, "summary_pcs.json")))
for g in M.GROUPS:
    ok(f"{g}: screen equals the stored PCM1 verdict", out[g]["criteria"] == stored[g]["PCM1"]["criteria"] and out[g]["advance"] == stored[g]["PCM1"]["advance"])
t = open(os.path.join(tmp, "SUMMARY_PCS.md")).read(); ok("scale differences are zero when both arms are the same outputs", t.count("(the scale change only).** mAP +0.0000; U/N +0.0000; total pair +0.0%; P(collision given no shared label) +0.0%; S4 +0.0000") == 3); ok("columns present", "| reading | CURRENT | original PCM1 | scaled PCM1 |" in t); ok("no-label row present", "P(collision given no shared label) |" in t); ok("every axis present", t.count("own lift (primary / slot 2 / action / scene)") == 3)
lp = os.path.join(tmp, "PCS1", "decoding", "nus_base_s42.log"); x = open(lp).read(); open(lp, "w").write(x.split("\n", 1)[1]); ok("fault INCOMPLETE: decoder without the hash-0 line", any("hash-0" in m for m in M.S.cell("nus_base")["missing"]))
good = {"local": {"new": 1., "old": 1., "ratio": 1.}, "text": {"new": 1., "old": 1., "ratio": 1.02}}; orig = {"grad_ratio": {"local": {"old": 1.}, "text": {"old": 1.}}}
ok("ratio check passes inside the range", all(M.ratio_check({"grad_ratio": good}, orig).values())); bad = json.loads(json.dumps(good)); bad["local"]["ratio"] = 1.2; ok("ratio check fails at 1.2", not all(M.ratio_check({"grad_ratio": bad}, orig).values())); bad = json.loads(json.dumps(good)); bad["text"]["old"] = 1.1; ok("ratio check fails on a different initial gradient", not all(M.ratio_check({"grad_ratio": bad}, orig).values()))
shutil.rmtree(tmp); print("\n" + ("ALL EXPECTATIONS HELD" if not fails else "FAILED: " + str(fails))); sys.exit(1 if fails else 0)
