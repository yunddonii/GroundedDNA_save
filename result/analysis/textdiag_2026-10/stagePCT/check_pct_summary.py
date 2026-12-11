"""Replay summarize_pct.py on real completed outputs (2026-11-05): the PCS scorer outputs stand in for the PCT arm in a temp dir. The screen must equal the stored PCS verdict; a broken input must give INCOMPLETE. No scorer, model or training."""
import contextlib, importlib.util, io, json, os, shutil, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); PQ = os.path.join(os.path.dirname(HERE), "stagePCS")
s = importlib.util.spec_from_file_location("summarize_pct", os.path.join(HERE, "summarize_pct.py")); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
fails = []; tmp = tempfile.mkdtemp(); stored = json.load(open(os.path.join(PQ, "summary_pcs.json")))
def ok(n, c, note=""):
    print(f"{'ok  ' if c else 'FAIL'} {n} {note}"); (c) or fails.append(n)
shutil.copytree(os.path.join(PQ, "out", "PCS1"), os.path.join(tmp, "PCT0")); M.S.OUT = tmp; M.OUT = tmp; M.HERE = tmp; M.S.cell_rc0 = lambda t: True; M.S.run_dir = lambda t: None
M.S.TAG = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15PCS1_N44_s42", "nus_base": "td1_nus_V6fK64apG0PSPCS1_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PSPCS1_N9_s42"}; M.TAG = M.S.TAG
try:
    with contextlib.redirect_stdout(io.StringIO()):
        M.main()
except SystemExit as e:
    ok("complete on real outputs (exit 0)", e.code == 0, str(e.code))
out = json.load(open(os.path.join(tmp, "summary_pct.json")))
for g in M.GROUPS:
    ok(f"{g}: screen equals the stored PCS verdict", out[g]["criteria"] == stored[g]["criteria"] and out[g]["advance"] == stored[g]["advance"])
t = open(os.path.join(tmp, "SUMMARY_PCT.md")).read(); ok("no-label row and every axis present", t.count("P(collision given no shared label) |") == 3 and t.count("own lift (primary / slot 2 / action / scene)") == 3); ok("codeword AP is labelled post-hoc", t.count("post-hoc reading, not a screen item") == 3)
lp = os.path.join(tmp, "PCT0", "decoding", "nus_base_s42.log"); x = open(lp).read(); open(lp, "w").write(x.split("\n", 1)[1]); ok("fault INCOMPLETE: decoder without the hash-0 line", any("hash-0" in m for m in M.S.cell("nus_base")["missing"]))
rec = {"old_norm": .01, "new_norm_unscaled": .05, "unscaled_ratio": 5., "post_scale_ratio": 1., "rng_unchanged": True, "epoch": 0, "i_n_shape": [64, 4, 12], "t_n_shape": [64, 4, 12]}; ok("calibration check passes a good record", all(M.calib_check(rec, "x").values()))
for k, v in (("unscaled_ratio", 11.), ("post_scale_ratio", 1.2), ("rng_unchanged", False), ("epoch", 1)):
    b = dict(rec); b[k] = v; ok(f"calibration check catches {k}", not all(M.calib_check(b, "x").values()))
good = {"calls": 70, "skipped": 0, "p_pos": .4, "p_neg": .01, "b": 1., "loss": 1., "known_share": .7}; d = tempfile.mkdtemp(); st = {"per_epoch": {"0": {"text": {str(m): good for m in range(1, 5)}}, "1": {"text": {str(m): good for m in range(1, 5)}}}}; json.dump(st, open(os.path.join(d, "pcm_stats.json"), "w")); ok("stats check passes text-only", all(M.stats_text(d, 70, 1, "x")[0].values()))
st["per_epoch"]["1"]["local"] = {"1": good}; json.dump(st, open(os.path.join(d, "pcm_stats.json"), "w")); ok("stats check catches local statistics", not all(M.stats_text(d, 70, 1, "x")[0].values()))
pr = {"first_batch": {"forwards": [{"eq": {"clean": {"tokens": False, "global": False}, "aug0": {"tokens": True, "global": True}, "aug1": {"tokens": False, "global": False}}}, {"eq": {"clean": {"tokens": False, "global": False}, "aug0": {"tokens": False, "global": False}, "aug1": {"tokens": True, "global": True}}}]}, "forwards_per_batch_set": [2], "train_batches": 140, "train_forwards": 280, "rng_unchanged_by_probe": True, "revive_step_before_f1_f2_and_next_batch": [0, 1, 2]}
ok("probe check passes aug0 / aug1", all(M.probe_check(pr).values())); b = json.loads(json.dumps(pr)); b["first_batch"]["forwards"][0]["eq"]["clean"] = {"tokens": True, "global": True}; b["first_batch"]["forwards"][0]["eq"]["aug0"] = {"tokens": False, "global": False}; ok("probe check catches a clean first forward", not all(M.probe_check(b).values()))
shutil.rmtree(tmp); shutil.rmtree(d); print("\n" + ("ALL EXPECTATIONS HELD" if not fails else "FAILED: " + str(fails))); sys.exit(1 if fails else 0)
