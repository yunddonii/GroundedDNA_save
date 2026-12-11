"""PCR data-free check (2026-11-05; decision_pct_completed_repeat_20261105 section 3). No model, GPU or training; existing JSON outputs and synthetic records only. Training-seed propagation, unchanged recipe, unique output paths, per-seed reference binding, aggregation, INCOMPLETE on missing or mismatched seeds. Exit 0 only if every expectation holds."""
import contextlib, hashlib, importlib.util, io, json, os, shlex, shutil, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); PT = os.path.join(TD, "stagePCT"); V6 = os.path.join(TD, "stageV6")
s = importlib.util.spec_from_file_location("summarize_pcr", os.path.join(HERE, "summarize_pcr.py")); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
fails = []
def ok(n, c, note=""):
    print(f"{'ok  ' if c else 'FAIL'} {n} {note}"); (c) or fails.append(n)
# commands: seed propagation, unchanged recipe, unique tags and paths
PAR = {"coco_T10W15": "cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s{}.cmd", "nus_base": "cmds_v6f/td1_nus_V6fK64apG0PS_N9_s{}.cmd", "flickr25k_base": "cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s{}.cmd"}; tags = []
for g, p in PAR.items():
    for sd in (43, 44):
        t = M.TPL[g].format(sd); tags.append(t); tok = shlex.split(open(os.path.join(V6, p.format(sd))).read()); new = shlex.split(open(os.path.join(HERE, "cmds", t + ".cmd")).read()); body = new[new.index("--") + 2:]
        ok(f"{t[:34]} s{sd}: seed propagated, only the tag differs from its parent", body[body.index("--random_seed") + 1] == str(sd) and [i for i, (a, b) in enumerate(zip(tok[2:], body)) if a != b] == [tok[2:].index("--tag") + 1] and len(body) == len(tok) - 2)
        ok(f"{t[:34]} s{sd}: new route, PCR entry, stagePCM relation", "/data/yschoi/gdna_fixedh_route/pcr" in new and os.path.basename(new[1]) == "pcr_entry.py" and "stagePCM/relation" in new[new.index("--relation") + 1])
ok("6 unique commands, nothing else", len(set(tags)) == 6 and sorted(os.listdir(os.path.join(HERE, "cmds"))) == sorted(t + ".cmd" for t in tags))
# objective not copied; the entry reads stagePCT under its pinned digests
e = open(os.path.join(HERE, "pcr_entry.py")).read(); ok("no objective file in this stage", not os.path.exists(os.path.join(HERE, "pct_core.py")) and not os.path.exists(os.path.join(HERE, "overlay")))
te = open(os.path.join(PT, "pct_entry.py")).read(); sha = hashlib.sha256; ok("entry keeps stagePCT's overlay digests", te[te.index("OVL_SHA ="):te.index("\n", te.index("OVL_SHA ="))] in e and 'pct_core.__file__ == os.path.join(PT, "pct_core.py")' in e)
ok("overlay digests match the files", all(sha(open(os.path.join(PT, "overlay", n), "rb").read()).hexdigest() in e for n in ("train_siglip2.py", "loss_siglip2.py")))
ok("gamma files go to this stage", 'GF = os.path.join(HERE, "out", "gamma", TAG + ".json")' in e and 'assert not os.path.exists(GF)' in e)
# per-seed references
R = M.refs(); ok("9 reference rows", sorted(R) == sorted(f"{g}|{sd}" for g in M.GROUPS for sd in M.SEEDS))
good = all(f"_s{k.split('|')[1]}" in v["parent_tag"] and all(x["result_dir"] is None or f"_s{k.split('|')[1]}+" in x["result_dir"] for x in v["endpoints"].values()) for k, v in R.items()); ok("every reference endpoint belongs to its own seed", good)
ok("files unchanged since the manifest", all(sha(open(x["path"], "rb").read()).hexdigest() == x["sha256"] for v in R.values() for x in v["endpoints"].values()))
ok("6 decoders to produce, 3 existing", sum(v["hash0_status"].startswith("to be") for v in R.values()) == 6 and sum(v["hash0_status"].startswith("existing") for v in R.values()) == 3)
# args: the pinned helper's seed 42 check is replaced by the pair's own seed
g = "nus_base"; a = M.S.args_of(R[f"{g}|43"]["run_dir"]); a["ema_writer"] = "caption"; a.update({k: v for k, v in M.S.ONLY_NEW[g].items()}); ok("args check accepts a run equal to its seed's parent", not M.args_bad(a, M.S.args_of(R[f"{g}|43"]["run_dir"]), g, 43))
b = dict(a, random_seed="44"); ok("args check catches a wrong seed", "random_seed" in M.args_bad(b, M.S.args_of(R[f"{g}|43"]["run_dir"]), g, 43)); b = dict(a, val_split_seed="7"); ok("args check catches a changed val split", len(M.args_bad(b, M.S.args_of(R[f"{g}|43"]["run_dir"]), g, 43)) > 0)
# real seed-42 evidence through the seed-aware path equals the stored PCT verdict
st = json.load(open(os.path.join(PT, "summary_pct.json")))
for g in M.GROUPS:
    r = M.pair(g, 42); ok(f"{g} s42: complete, screen equals the stored PCT verdict", not r["missing"] and r["criteria"] == st[g]["criteria"], str(r["missing"])[:80])
    r = M.pair(g, 43); ok(f"{g} s43: INCOMPLETE now (no outputs yet), not substituted", len(r["missing"]) > 0)
# a wrong-seed output under the right name is refused
tmp = tempfile.mkdtemp(); shutil.copytree(os.path.join(PT, "out", "PCT0"), os.path.join(tmp, "PCR")); [shutil.copy(os.path.join(tmp, "PCR", k, x), os.path.join(tmp, "PCR", k, x.replace("_s42", "_s43"))) for k in ("mideval", "collision", "near", "decoding") for x in os.listdir(os.path.join(tmp, "PCR", k)) if "_s42" in x]; [shutil.copy(os.path.join(tmp, "PCR", "near", "gstrat", x), os.path.join(tmp, "PCR", "near", "gstrat", x.replace("_s42", "_s43"))) for x in os.listdir(os.path.join(tmp, "PCR", "near", "gstrat")) if "_s42" in x]
sv = M.OUT; M.OUT = tmp; r = M.pair("nus_base", 43); M.OUT = sv; shutil.rmtree(tmp); ok("seed-42 files named as seed 43 are refused by result_dir", any("result_dir" in m for m in r["missing"]), str(r["missing"])[:90])
# a changed reference is refused, not silently used
sv = dict(M.refs()["nus_base|42"]["endpoints"]["mideval"]); M.refs()["nus_base|42"]["endpoints"]["mideval"]["sha256"] = "0" * 64; r = M.pair("nus_base", 42); M.refs()["nus_base|42"]["endpoints"]["mideval"].update(sv); ok("a CURRENT endpoint with a different digest is refused", any("changed since" in m for m in r["missing"]))
sv = M.refs()["nus_base|42"]["hash0_sha256"]; M.refs()["nus_base|42"]["hash0_sha256"] = "0" * 64; r = M.pair("nus_base", 42); M.refs()["nus_base|42"]["hash0_sha256"] = sv; ok("a pinned hash-0 decoder with a different digest is refused", any("hash-0 decoder changed" in m for m in r["missing"]))
# the CURRENT references of all three seeds share rows, captions, split and policy, and a candidate that differs is refused
same = True
for g in M.GROUPS:
    for k, (sub, fs) in M.IDF.items():
        sig = {json.dumps([json.load(open(M.refs()[f"{g}|{sd}"]["endpoints"][k]["path"])).get(x) for x in fs], sort_keys=True) for sd in M.SEEDS}; same = same and len(sig) == 1
    same = same and len({json.load(open(M.refs()[f"{g}|{sd}"]["endpoints"]["collision"]["path"])).get("N") for sd in M.SEEDS}) == 1
ok("CURRENT row / caption / split / policy fields agree across seeds 42, 43, 44 on each dataset", same)
tmp = tempfile.mkdtemp(); dst = os.path.join(tmp, "c"); shutil.copytree(os.path.join(PT, "out", "PCT0"), dst); pm = os.path.join(dst, "mideval", "nus_base_s42.json"); j = json.load(open(pm)); j["n_db"] = j["n_db"] - 1; json.dump(j, open(pm, "w")); pn = os.path.join(dst, "near", "nus_base_s42.json"); j = json.load(open(pn)); j["rows"] = -1; json.dump(j, open(pn, "w")); pc = os.path.join(dst, "collision", "nus_base_s42.json"); j = json.load(open(pc)); j["N"] = j["N"] - 1; json.dump(j, open(pc, "w"))
sv_cd = M.cand_dir; M.cand_dir = lambda sd: dst; r = M.pair("nus_base", 42); M.cand_dir = sv_cd; shutil.rmtree(tmp); ok("a candidate on different rows is refused, three ways", sum("identity differs" in m for m in r["missing"]) == 2 and any("collision N differs" in m for m in r["missing"]), str(r["missing"])[:120])
# the cell check on the finished seed-42 cells, and with nothing there
ok("cell checks pass on the real seed-42 PCT cells", M.check_cells(seeds=(42,), root="/data/yschoi/gdna_fixedh_route/pct/result", gamma_root=os.path.join(PT, "out")))
ok("cell checks fail while no seed-43 / 44 cell exists", not M.check_cells())
# the whole rendering path: seed 42 repeated three times gives its own verdict with SD 0; one missing seed makes the dataset INCOMPLETE
real_pair = M.pair; base = {g: real_pair(g, 42) for g in M.GROUPS}; tmp = tempfile.mkdtemp(); sv_here = M.HERE; M.HERE = tmp
def run_main():
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            M.main()
    except SystemExit as e:
        return e.code, open(os.path.join(tmp, "SUMMARY_PCR.md")).read(), json.load(open(os.path.join(tmp, "summary_pcr.json")))
    raise AssertionError("main did not exit")
M.pair = lambda g, s: dict(base[g], seed=s); rc, md, js = run_main()
ok("rendering replay: exit 0, no INCOMPLETE, every required section", rc == 0 and "INCOMPLETE" not in md and all(f"## {g}" in md for g in M.GROUPS) and md.count("| CURRENT |") == 9 and md.count("| PCT |") == 9 and md.count("Paired 3-seed mean") == 3 and md.count("New seeds only") == 3 and "seed-42 verdict stays FAIL" in md and "decoding coverage" in md and "exact P(share" in md)
ok("rendering replay: identical seeds give the seed-42 verdict with SD 0", all(js[g]["aggregate"]["criteria"] == base[g]["criteria"] and js[g]["aggregate"]["mAP"][1] == 0.0 and abs(js[g]["aggregate"]["mAP"][0] - base[g]["dmAP"]) < 1e-12 for g in M.GROUPS))
M.pair = lambda g, s: (dict(base[g], seed=s, missing=["candidate scorer outputs"]) if (g, s) == ("nus_base", 44) else dict(base[g], seed=s)); rc, md, js = run_main()
ok("rendering replay: one missing seed gives exit 1, INCOMPLETE on that dataset only, no verdict", rc == 1 and md.count("3-seed aggregate INCOMPLETE") == 1 and "gate" not in js["nus_base"]["aggregate"] and "gate" in js["coco_T10W15"]["aggregate"] and "INCOMPLETE on at least one dataset" in md)
M.pair = real_pair; M.HERE = sv_here; shutil.rmtree(tmp)
# aggregation on synthetic records with hand-known answers
def rec(sd, dm, du, ds, dp, own_c, own_d, near_c, near_d, ac, ad, nc, nd, valid=1.0, L=15):
    own_c, own_d, near_c, near_d, ac, ad = map(np.array, (own_c, own_d, near_c, near_d, ac, ad))
    return {"seed": sd, "missing": [], "dmAP": dm, "dUB": du, "dUK": 0.0, "dS4": ds, "dpair": dp, "own_rel": (own_d / own_c - 1).tolist(), "p1_rel": (near_d / near_c - 1).tolist(), "dec_d": (ad - ac).tolist(), "nl_c": nc, "nl_d": nd, "valid": valid, "L": L}
o1, o2 = [1, 1, 1, 1], [1.1, 1.1, 1.1, 1.1]; a0 = [.5, .5, .5, .5]
rs = [rec(42, .01, .02, .1, -1e-4, [1, 1, 1, 1], [2, 1, 1, 1], o1, o2, a0, a0, 1e-4, 2e-4), rec(43, .03, .02, .1, -3e-4, [4, 1, 1, 1], [4, 1, 1, 1], o1, o2, a0, a0, 1e-4, 1e-4), rec(44, -.01, .02, .1, 1e-4, [1, 1, 1, 1], [1, 1, 1, 1], o1, o2, a0, a0, 2e-4, 1e-4)]
ag = M.aggregate(rs); ok("mean and sample SD of paired deltas", abs(ag["mAP"][0] - .01) < 1e-12 and abs(ag["mAP"][1] - .02) < 1e-12, str(ag["mAP"]))
ok("own rel is the seedwise mean, not a ratio of means", abs(ag["own"][0][0] - 1 / 3) < 1e-12 and abs((2 + 4 + 1) / (1 + 4 + 1) - 1 - 1 / 3) > .1, f"{ag['own'][0][0]:.4f} vs ratio of means {(7 / 6 - 1):.4f}")
ok("conditional no-label: mean absolute and seedwise relative", abs(ag["nl_abs"][0] - 0.0) < 1e-12 and abs(ag["nl_rel_mean"] - (1.0 + 0 - .5) / 3) < 1e-12)
ok("all gates pass on these means", ag["gate"] and ag["advance_eligible"]);
x = [dict(r) for r in rs]; x[1] = dict(x[1], valid=.9); ok("one invalid artifact fails validity, not averaged away", not M.aggregate(x)["criteria"]["validity 1.0 / 15"])
x = [dict(r) for r in rs]; x[1] = dict(x[1], missing=["candidate scorer outputs"]); a2 = M.aggregate(x); ok("a missing seed makes the aggregate INCOMPLETE", not a2["complete"] and "gate" not in a2)
ok("two seeds only is INCOMPLETE", not M.aggregate(rs[:2])["complete"]); ok("a duplicated seed is INCOMPLETE", not M.aggregate([rs[0], rs[0], rs[2]])["complete"])
x = [dict(r) for r in rs]; x[0] = dict(x[0], dmAP=-.10); ok("mAP mean below -.008 fails", not M.aggregate(x)["criteria"]["mAP delta >= -.008"])
x = [dict(r, dec_d=[-.01, 0, 0, 0]) for r in rs]; ok("one AP axis below -.005 fails", not M.aggregate(x)["criteria"]["decoding AP delta >= -.005 every axis"])
x = [dict(r, dUB=.0099) for r in rs]; ok("U/N +.0099 is not advance-eligible", not M.aggregate(x)["advance_eligible"]); x = [dict(r, dpair=1e-5) for r in rs]; ok("mean pair up is not advance-eligible", not M.aggregate(x)["advance_eligible"])
print(f"\n{'ALL EXPECTATIONS HELD' if not fails else 'FAILED: ' + str(fails)}"); sys.exit(1 if fails else 0)
