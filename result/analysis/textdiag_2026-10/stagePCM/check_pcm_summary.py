"""Replay summarize_pcm.py on real completed outputs (2026-11-05): the V1 scorer outputs stand in for both PCM arms in a temp dir. The screen must equal the stored V1 verdict; a broken input must give INCOMPLETE. No scorer, model or training."""
import importlib.util, io, json, os, shutil, sys, tempfile, contextlib
HERE = os.path.dirname(os.path.abspath(__file__)); V1 = os.path.join(os.path.dirname(HERE), "stageV1")
s = importlib.util.spec_from_file_location("summarize_pcm", os.path.join(HERE, "summarize_pcm.py")); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
tmp = tempfile.mkdtemp(); stored = json.load(open(os.path.join(V1, "summary_v1.json"))); fails = []
def ok(n, c, note=""):
    print(f"{'ok  ' if c else 'FAIL'} {n} {note}"); (c) or fails.append(n)
V1T = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15V1C_N44_s42", "nus_base": "td1_nus_V6fK64apG0PSV1C_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PSV1C_N9_s42"}
for a in M.ARMS:
    shutil.copytree(os.path.join(V1, "out", "V1C"), os.path.join(tmp, a)); M.TAG[a] = dict(V1T)
M.S.OUT = tmp; M.HERE = tmp; M.S.cell_rc0 = lambda t: True; M.S.run_dir = lambda t: None
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        M.main()
except SystemExit as e:
    ok("complete on real outputs (exit 0)", e.code == 0, str(e.code))
out = json.load(open(os.path.join(tmp, "summary_pcm.json")))
for g in M.GROUPS:
    for a in M.ARMS:
        ok(f"{g} {a}: screen equals the stored V1 verdict", out[g][a]["criteria"] == stored[g]["criteria"] and out[g][a]["advance"] == stored[g]["advance"])
txt = open(os.path.join(tmp, "SUMMARY_PCM.md")).read(); ok("uncertainty line is zero when both arms are the same outputs", "not calibrated absolute uncertainty).** mAP +0.0000; U/N +0.0000; pair +0.0%" in txt); ok("V1 comparator column present", "| reading | CURRENT | V1 | PCM0 | PCM1 |" in txt); ok("two arms counted", "PCM0 0 / 3 pass" in txt and "PCM1 0 / 3 pass" in txt)
lp = os.path.join(tmp, "PCM1", "decoding", "nus_base_s42.log"); t = open(lp).read(); open(lp, "w").write(t.split("\n", 1)[1]); M.S.ARM = "PCM1"; M.S.TAG = M.TAG["PCM1"]; ok("fault INCOMPLETE: decoder without the hash-0 line", any("hash-0" in x for x in M.S.cell("nus_base")["missing"]))
good = {"calls": 70, "skipped": 0, "p_pos": .4, "p_neg": .01, "b": 1., "loss": 1., "known_share": .7, "s": 0., "rows_no_pos": 0, "rows": 64, "no_pos_row_share": 0.}
st = {"per_epoch": {"0": {"local": {str(m): good for m in range(1, 5)}, "text": {str(m): good for m in range(1, 5)}}, "1": {"local": {str(m): good for m in range(1, 5)}, "text": {str(m): good for m in range(1, 5)}}}}
d = tempfile.mkdtemp(); json.dump(st, open(os.path.join(d, "pcm_stats.json"), "w")); ok("stats_check passes a complete record", all(M.stats_check(d, 70, 1, "x")[0].values()))
st["per_epoch"]["1"]["text"].pop("3"); json.dump(st, open(os.path.join(d, "pcm_stats.json"), "w")); ok("stats_check catches a missing axis", not all(M.stats_check(d, 70, 1, "x")[0].values()))
shutil.rmtree(tmp); shutil.rmtree(d); print("\n" + ("ALL EXPECTATIONS HELD" if not fails else "FAILED: " + str(fails))); sys.exit(1 if fails else 0)
