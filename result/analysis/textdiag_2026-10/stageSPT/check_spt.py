"""SPT offline checks (2026-11-08; from stageSVT/check_svt.py). No scorer, no trainer. Run with CUDA_VISIBLE_DEVICES empty. Each check can fail:
1. Every generated command is compared with its stored SVPD command, token by token, and with CURRENT plus the registered flags.
2. The args check accepts the arm, accepts the real SVPD cells, and refuses each single deviation, on the three real CURRENT args.
3. The summary is replayed on the real SVPD outputs: the screen must equal the stored verdict, SPT − SVPD must be zero, recovered 0, kept 1; broken inputs must give INCOMPLETE.
4. The overlay: exact rebuild, only its two hunks differ, and on the real loss method the instance and none forms are unchanged, the soft form with dynamic inputs equals a hand computation and differs from the static form, without dynamic inputs it equals the worktree. Mutants of the hunk must be caught by the hand verdict.
5. The plan probe on the real model with a synthetic CLIP: Plan Detach on shows no plan gradient, off shows one.
6. The smoke verdict refuses records of the wrong branch, including each single wrong field.
7. The entry refuses a changed overlay and a loss module imported from elsewhere, before making any directory."""
import contextlib, importlib.util, io, json, os, shlex, shutil, subprocess, sys, tempfile, types
WT = "/home/yschoi/gdna_textdiag"; sys.path.insert(0, WT)
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); PDSD = os.path.join(TD, "stagePDS"); V6 = os.path.join(TD, "stageV6"); sys.path.insert(0, HERE)
s = importlib.util.spec_from_file_location("summarize_spt", os.path.join(HERE, "summarize_spt.py")); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
S = M.S; fails = []; PY = sys.executable; ENTRY = os.path.join(HERE, "storage_entry.py"); OVF = os.path.join(HERE, "overlay", "loss_siglip2.py"); OVERLAY_DG = M.OVL_SHA


def ok(n, c, note=""):
    print(f"{'ok  ' if c else 'FAIL'} {n} {note}"); (c) or fails.append(n)


def dg(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# 1. commands
CUR = {"coco": "cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s42.cmd", "nus": "cmds_v6f/td1_nus_V6fK64apG0PS_N9_s42.cmd", "flickr": "cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd"}
TAGS = {"coco": "td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42", "nus": "td1_nus_V6fK64apG0PS{a}_N9_s42", "flickr": "td1_flickr_V6fK64apG0PS{a}_N9_s42"}
EXTRA = ["--routing_plan_detach_pool", "--cibhash_local_target", "axis_soft", "--cibhash_local_target_tau", "0.1"]


def val(t, k):
    return t[t.index(k) + 1]


def split(p):
    full = shlex.split(open(p).read()); i = full.index("train_siglip2.py"); return full[:i], full[i + 1:]


for ds, rel in CUR.items():
    base = shlex.split(open(os.path.join(V6, rel)).read())[2:]; tag, old = TAGS[ds].format(a="SPT"), TAGS[ds].format(a="SVPD")
    pre, t = split(os.path.join(HERE, "cmds", tag + ".cmd")); _, o = split(os.path.join(PDSD, "cmds", old + ".cmd"))
    ok(f"{tag}: this stage's entry and the spt /data route", os.path.realpath(pre[1]) == os.path.realpath(ENTRY) and val(pre, "--route") == "/data/yschoi/gdna_fixedh_route/spt")
    r = list(o); r[r.index("--tag") + 1] = tag
    ok(f"{tag}: equal to the stored SVPD command except the tag", t == r)
    r = list(base); r[r.index("--tag") + 1] = tag
    ok(f"{tag}: equal to CURRENT except the tag and the registered flags", t == r + EXTRA)
    ok(f"{tag}: dynamic flags kept, skip_global kept, unsupervised, no gumbel, 5 slots, seed 42", "--cibhash_dynamic_tau" in t and "--cibhash_dynamic_tau_skip_global" in t and "--ntxent_dynamic_tau" in t and val(t, "--hash_target_mode") == "siglip_cos" and "--no_gumbel_softmax" in t and val(t, "--num_semantic_parts") == "5" and val(t, "--random_seed") == "42")
pre, t = split(os.path.join(HERE, "cmds", M.SMK + ".cmd")); _, o = split(os.path.join(PDSD, "cmds", M.SMK_SVPD + ".cmd")); r = list(o); r[r.index("--tag") + 1] = M.SMK
ok("smoke: two epochs with eval on both, equal to the SVPD smoke except the tag", val(t, "--stop_after_epoch") == "1" and val(t, "--eval_every") == "1" and t == r and os.path.realpath(pre[1]) == os.path.realpath(ENTRY))
runner = open(os.path.join(HERE, "run_spt.sh")).read()
ok("runner reads no official or terminal path", not any(x in runner for x in ("stageT", "APPROVAL_FILE", "official", "test_coco")))
ok("runner keeps hash 0 on the decoder", "env PYTHONHASHSEED=0" in runner and "[hash] PYTHONHASHSEED=0" in runner)
ok("runner counts 3 cells' scorers and decoders", "of 3" in runner and "(budget 3)" in runner and runner.count("for arm in SPT") == 2 and "| wc -l" in runner)
ok("the three cells start on three GPUs, none queued", "cell ${G[0]} $(tag coco SPT) 10800 &" in runner and "cell ${G[1]} $(tag nus SPT) 3600 &" in runner and "cell ${G[2]} $(tag flickr25k SPT) 3600 &" in runner)
ok("the smoke runs under both probes", 'for a in SPT; do T=$(SMK $a)' in runner and "$O/path_probe.py --arm $a" in runner and "stageV1/smoke_probe.py --expect aug0" in runner)
mon = open(os.path.join(HERE, "monitor_spt.sh")).read()
ok("monitor watches this stage's status and processes", "runs/spt_cells.status" in mon and "SPT_N|SPTSMK|stageSPT/out/" in mon and "gdna_fixedh_route/spt" in mon)
ok("the input probe accepts this entry's file name", os.path.basename(ENTRY) == "storage_entry.py" and '"storage_entry.py"' in open(os.path.join(TD, "stageV1", "smoke_probe.py")).read())

# 2. args check against the three real CURRENT args
PT = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42", "nus_base": "td1_nus_V6fK64apG0PS{a}_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PS{a}_N9_s42"}
for g in M.GROUPS:
    p = S.args_of(S.parent_dir(g)); only = S.ONLY_NEW[g]
    ok(f"{g}: parent has the facts the arm rests on", p.get("cibhash_dynamic_tau") == "True" and p.get("cibhash_dynamic_tau_skip_global") == "True" and p.get("cibhash_dynamic_tau_space") == "raw" and p.get("cibhash_temperature") == "0.3" and p.get("cibhash_dynamic_tau_alpha") == "0.3" and p.get("cibhash_ntxent_source") == "visual_token" and p.get("cibhash_path", "text") == "text" and p.get("cibhash_local_target") == "instance" and p.get("text_hash_ntxent_target") == "instance" and p.get("cibhash_local_queue") == "0")
    a = dict(p); a.update(only); a.update(M.FLAGS); a.update(tag="x", date="x", save_result_path="x", save_log_path="x", save_model_state_path="x")
    ok(f"{g}: the pre-registered change is accepted", not S.args_bad(a, p, S.PATHS, only), str(S.args_bad(a, p, S.PATHS, only)))
    real = S.args_of(M.svpd_dir(M.TAG_SVPD[g]))
    ok(f"{g}: the real SVPD cell passes this check", not S.args_bad(real, p, S.PATHS, only), str(S.args_bad(real, p, S.PATHS, only)))
    ok(f"{g}: args_diff is empty on itself and sees a change", not M.args_diff(real, real, S.PATHS) and bool(M.args_diff(dict(real, cibhash_temperature="0.2"), real, S.PATHS)))
    for k, v in (("routing_plan_detach_pool", "False"), ("routing_key_source", "packed_dense"), ("routing_space", "clip_dense"), ("sinkhorn_epsilon_init", "0.15"), ("lambda_wasserstein", "0.01"), ("hash_target_mode", "jaccard"), ("random_seed", "43"),
                 ("cibhash_dynamic_tau", "False"), ("cibhash_dynamic_tau_skip_global", "False"), ("cibhash_dynamic_tau_alpha", "0.9"), ("cibhash_temperature", "0.2"), ("cibhash_local_target", "instance"), ("cibhash_local_target_tau", "0.2"), ("cibhash_local_queue", "4096"),
                 ("text_hash_ntxent_target", "axis_soft"), ("text_hash_ntxent_target_tau", "0.1"), ("ntxent_dynamic_tau", "False")):
        b = dict(a); b[k] = v; ok(f"{g}: refuses {k}={v}", bool(S.args_bad(b, p, S.PATHS, only)))

# 3. replay on the real SVPD outputs
stored = json.load(open(os.path.join(PDSD, "summary_pds.json")))
ORIG = dict(cell_rc0=S.cell_rc0, run_dir=S.run_dir)
tmp = tempfile.mkdtemp(); shutil.copytree(os.path.join(PDSD, "out", "SVPD"), os.path.join(tmp, "SPT"), ignore=shutil.ignore_patterns("*.pth"))
M.TAG["SPT"] = {g: PT[g].format(a="SVPD") for g in M.GROUPS}; M.OUT = tmp; S.OUT = tmp; M.HERE = tmp; S.cell_rc0 = lambda t: True; S.run_dir = lambda t: None
try:
    with contextlib.redirect_stdout(io.StringIO()):
        M.main()
except SystemExit as e:
    ok("replay: complete on real outputs (exit 0)", e.code == 0, str(e.code))
out = json.load(open(os.path.join(tmp, "summary_spt.json"))); txt = open(os.path.join(tmp, "SUMMARY_SPT.md")).read()
for g in M.GROUPS:
    ok(f"{g}: replayed screen equals the stored SVPD verdict", out[g]["SPT"]["criteria"] == stored[g]["SVPD"]["criteria"] and out[g]["SPT"]["advance"] == stored[g]["SVPD"]["advance"] and out[g]["SPT"]["gate"] == stored[g]["SVPD"]["gate"])
    rd = out[g]["readings"]
    ok(f"{g}: when SPT is the SVPD output, recovered is 0 or undefined and kept is 1", rd["mAP"] in (None, 0.0) and rd["S4"] in (None, 0.0) and rd["pair"] == 1.0 and rd["P_no_label"] == 1.0, str(rd))
ZERO = "mAP +0.0000; U/N +0.0000; pair +0.0%; P(collision given no shared label) +0.0%; S4 +0.0000"
ok("SPT − SVPD is zero on all three when SPT is the SVPD output", txt.count("same target, same Plan Detach).** " + ZERO) == 3)
ok("SPT − PD is printed on NUS and Flickr only, and is not zero", txt.count("**SPT − PD") == 2 and ("both with Plan Detach).** " + ZERO) not in txt)
ok("the table has every stored arm on every dataset", "| reading | CURRENT | SVPD | SV | NDT | SPT |" in txt.split("## nus_base")[0] and txt.count("| reading | CURRENT | PD | SVPD | SV | NDT | SPT |") == 2)
ok("the no-label probability is printed on every dataset", txt.count("| P(collision given no shared label) |") == 3)
ok("a failing screen is printed as FAIL", "-> FAIL." in txt)
ok("readings: hand values", M.recovered(10, 8, 6) == .5 and M.recovered(10, 8, 12) is None and M.kept(10, 8, 6) == .5 and M.kept(10, 11, 6) == -.25 and M.kept(10, 8, 10) is None)
S.ARM = "SPT"; S.TAG = M.TAG["SPT"]
lp = os.path.join(tmp, "SPT", "decoding", "nus_base_s42.log"); t0 = open(lp).read(); open(lp, "w").write(t0.split("\n", 1)[1])
ok("fault INCOMPLETE: decoder without the hash-0 line", bool(S.cell("nus_base")["missing"]))
os.remove(os.path.join(tmp, "SPT", "mideval", "coco_T10W15_s42.json"))
ok("fault INCOMPLETE: missing mideval output", bool(S.cell("coco_T10W15")["missing"]))
shutil.rmtree(tmp); S.cell_rc0 = ORIG["cell_rc0"]; S.run_dir = ORIG["run_dir"]

# 4. the overlay on the real loss method
import build_overlay                                          # noqa: E402
import path_probe                                             # noqa: E402
src = open(os.path.join(WT, "loss_siglip2.py")).read(); new = open(OVF).read()
ok("the overlay rebuilds exactly from the worktree file", build_overlay.build(src) == new)
ok("the three digest constants agree", dg(OVF) == OVERLAY_DG and f'OVL_SHA = "{OVERLAY_DG}"' in open(ENTRY).read())
ok("the worktree loss file is the pinned source", dg(os.path.join(WT, "loss_siglip2.py")) == build_overlay.LO)
import difflib                                                # noqa: E402
ud = [x for x in difflib.unified_diff(src.split("\n"), new.split("\n"), lineterm="", n=0) if not x.startswith(("---", "+++", "@@"))]; rem, add = [x[1:] for x in ud if x[0] == "-"], [x[1:] for x in ud if x[0] == "+"]
ok("the diff is the two hunks: one line replaced, 11 added, 2 places", rem == [build_overlay.H2[0].rstrip("\n")] and len(add) == 11 and sum("SPT" in x for x in add) == 4 and sum(1 for x in difflib.unified_diff(src.split("\n"), new.split("\n"), lineterm="", n=0) if x.startswith("@@")) == 2, f"removed {len(rem)}, added {len(add)}")


def load(text, name):
    p = os.path.join(tempfile.mkdtemp(), name + ".py"); open(p, "w").write(text); sp = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


lo_w, lo_o = load(src, "wt_loss"), load(new, "ovl_loss"); fw, fo = lo_w.DNACodonHashLoss._loss_cibhash_visual_per_codebook, lo_o.DNACodonHashLoss._loss_cibhash_visual_per_codebook; slf = types.SimpleNamespace()
g = torch.Generator().manual_seed(3); B, Mm, D, Dt, Tv, Al = 6, 5, 8, 16, .3, .3
v1, v2 = torch.randn(B, Mm, D, generator=g), torch.randn(B, Mm, D, generator=g); ax = F.normalize(torch.randn(B, Mm, Dt, generator=g), dim=-1); ttp, ttp2 = torch.randn(B, Mm, Dt, generator=g), torch.randn(B, Mm, Dt, generator=g)
DY = dict(text_part_raw=ttp, dynamic_tau_alpha=Al, dynamic_tau_skip_global=True); NO = dict(text_part_raw=None, dynamic_tau_alpha=0.0, dynamic_tau_skip_global=True); SO = dict(local_target="axis_soft", local_target_tau=.1, axis_text=ax)


def L(fn, **k):
    return float(fn(slf, v1, v2, temperature=Tv, **k)[0])


ok("overlay leaves the CURRENT form unchanged (instance, dynamic)", L(fo, **DY) == L(fw, **DY))
ok("overlay leaves the static instance form unchanged", L(fo, **NO) == L(fw, **NO))
ok("overlay leaves the global-only form unchanged", L(fo, local_target="none", **DY) == L(fw, local_target="none", **DY))
ok("without dynamic inputs the overlay equals the worktree soft form", L(fo, **NO, **SO) == L(fw, **NO, **SO))
hd, hs, lo, hi = path_probe.hand_forms(v1, v2, Tv, ttp, Al, ax, .1); ret = L(fo, **DY, **SO); rw = L(fw, **DY, **SO)
ok("overlay soft form equals the dynamic hand computation", abs(ret - hd) < 1e-5, f"{ret:.6f} {hd:.6f}")
ok("worktree soft form equals the static hand computation (it ignores the dynamic inputs)", abs(rw - hs) < 1e-5, f"{rw:.6f} {hs:.6f}")
ok("positive control: the dynamic form differs from the static form", abs(ret - rw) > 1e-3, f"{ret:.6f} {rw:.6f}")
ok("the dynamic form depends on the caption input", abs(L(fo, text_part_raw=ttp2, dynamic_tau_alpha=Al, dynamic_tau_skip_global=True, **SO) - ret) > 1e-4)
ok("hand verdict accepts the overlay on these tensors", M.hand_ok({"returned": ret, "dyn": hd, "static": hs, "tau_min": lo, "tau_max": hi}), f"tau {lo:.4f} {hi:.4f}")
ok("hand verdict refuses the worktree form on these tensors", not M.hand_ok({"returned": rw, "dyn": hd, "static": hs, "tau_min": lo, "tau_max": hi}))
ok("at a tiny target temperature the soft dynamic form equals the CURRENT form", abs(L(fo, text_part_raw=ttp, dynamic_tau_alpha=Al, dynamic_tau_skip_global=True, local_target="axis_soft", local_target_tau=1e-4, axis_text=ax) - L(fw, **DY)) < 1e-4)
ok("another target temperature gives another value", abs(ret - L(fo, text_part_raw=ttp, dynamic_tau_alpha=Al, dynamic_tau_skip_global=True, local_target="axis_soft", local_target_tau=.5, axis_text=ax)) > 1e-3)
lo_o.SPT_COUNTS.update(dyn=0, static=0); L(fo, **DY, **SO); c1 = dict(lo_o.SPT_COUNTS); lo_o.SPT_COUNTS.update(dyn=0, static=0); L(fo, **NO, **SO); c2 = dict(lo_o.SPT_COUNTS); lo_o.SPT_COUNTS.update(dyn=0, static=0); L(fo, **DY); c3 = dict(lo_o.SPT_COUNTS)
ok("counters: 4 dynamic terms per soft call with inputs, 4 static without, none on the instance form", c1 == {"dyn": 4, "static": 0} and c2 == {"dyn": 0, "static": 4} and c3 == {"dyn": 0, "static": 0}, f"{c1} {c2} {c3}")
tg = torch.tensor(1.0, requires_grad=True); r = fo(slf, v1 * tg, v2, temperature=Tv, **DY, **SO)[0]; r.backward()
ok("the soft dynamic form carries gradient to the visual tokens", tg.grad is not None and abs(float(tg.grad)) > 0)
MUT = (("the whole dynamic condition off", "                if use_dyn:   # (SPT overlay)", "                if False:   # (SPT overlay)"), ("alpha zero in the hunk", "_tau_ij = T * (1.0 + alpha * (_t_m_n", "_tau_ij = T * (1.0 + 0.0 * (_t_m_n"),
       ("another slot's captions", "_t_m_n = F.normalize(text_part_raw[:, m, :].float(), dim=-1)", "_t_m_n = F.normalize(text_part_raw[:, 0, :].float(), dim=-1)"), ("static logits under the dynamic label", "v_logit = (sim_raw.float() / _tau_ij).masked_fill(eye_ax, -1e9)", "v_logit = (sim_raw.float() / T).masked_fill(eye_ax, -1e9)"))
for name, a, b in MUT:
    assert new.count(a) == 1, a
    mu = load(new.replace(a, b), "mut_loss"); rm = float(mu.DNACodonHashLoss._loss_cibhash_visual_per_codebook(slf, v1, v2, temperature=Tv, **DY, **SO)[0])
    ok(f"mutant caught by the hand verdict: {name}", not M.hand_ok({"returned": rm, "dyn": hd, "static": hs, "tau_min": lo, "tau_max": hi}), f"{rm:.6f}")

# 5. the plan probe on the real model
from tests.test_train_routing_mode import _build, _forward, _inputs, _model_args  # noqa: E402
off, on = _build(_model_args(adapter_dropout=0.0), seed=0), _build(_model_args(adapter_dropout=0.0, routing_plan_detach_pool=True), seed=0); inp = _inputs(3)
r0, r1 = path_probe.plan_record(off, _forward(off, inp, with_text=True)), path_probe.plan_record(on, _forward(on, inp, with_text=True))
ok("with Plan Detach the probe sees no plan gradient", r1["flag"] is True and r1["plan_requires_grad"] and r1["tokens_requires_grad"] and r1["grad_norm"] in (None, 0.0), str(r1))
ok("positive control: without Plan Detach the probe sees one", r0["flag"] is False and r0["plan_requires_grad"] and r0["tokens_requires_grad"] and (r0["grad_norm"] or 0.0) > 0, str(r0))

# 6. smoke verdict: right records pass, wrong records fail
tmp = tempfile.mkdtemp(); os.makedirs(os.path.join(tmp, "smoke_probe")); M.OUT = tmp; n = M.P.SMOKE_BATCHES
good_plan = [{"flag": True, "plan_requires_grad": True, "tokens_requires_grad": True, "grad_norm": None}] * 2; gh = {"returned": 4.0, "dyn": 4.00001, "static": 4.2, "tau_min": .33, "tau_max": .39}


def rec(**kw):
    r = {"loss_file": os.path.realpath(OVF), "plan": good_plan, "local_calls": {"grad": n, "nograd": 0}, "local_targets": ["axis_soft"], "local_taus": [0.1], "use_dyn": [True], "alpha": [0.3], "skip_global": [True], "dyn_shape": [64, 5, 512],
         "centred_calls": {"grad": n, "nograd": 0}, "text_target": "instance", "text_tau": 0.2, "first_self_share": [.9, .75, .5, .8], "first_shape": [64, 5, 512], "counts": {"dyn": 4 * n, "static": 0}, "hand": [gh] * 3}
    r.update(kw); return r


def verdict(r):
    json.dump(r, open(os.path.join(tmp, "smoke_probe", "t.path.json"), "w"))
    with contextlib.redirect_stdout(io.StringIO()):
        return all(M.path_check("t").values())


ok("smoke verdict: the right record passes", verdict(rec()))
ok("smoke verdict: a plan gradient of exactly 0 also passes (the same statement as none)", verdict(rec(plan=[dict(good_plan[0], grad_norm=0.0)] * 2)))
for name, kw in (("the worktree loss module", {"loss_file": os.path.join(WT, "loss_siglip2.py")}), ("Plan Detach off", {"plan": [dict(good_plan[0], flag=False)] * 2}), ("a plan gradient present", {"plan": [dict(good_plan[0], grad_norm=5.0)] * 2}), ("one plan record", {"plan": good_plan[:1]}),
                 ("a train call missing", {"local_calls": {"grad": n - 1, "nograd": 0}}), ("a call without grad", {"local_calls": {"grad": n, "nograd": 1}}), ("instance target", {"local_targets": ["instance"]}), ("mixed targets", {"local_targets": ["axis_soft", "instance"]}),
                 ("wrong target temperature", {"local_taus": [0.2]}), ("no dynamic inputs", {"use_dyn": [False]}), ("dynamic inputs on some calls only", {"use_dyn": [True, False]}), ("wrong alpha", {"alpha": [0.0]}), ("slot 0 dynamic", {"skip_global": [False]}), ("wrong dynamic input shape", {"dyn_shape": [64, 6, 512]}), ("no dynamic input shape", {"dyn_shape": None}),
                 ("text target soft", {"text_target": "axis_soft"}), ("a centring call off by one", {"centred_calls": {"grad": n + 1, "nograd": 0}}), ("a centring call without grad", {"centred_calls": {"grad": n, "nograd": 1}}), ("a one-hot first target", {"first_self_share": [1.0, .999, .99, .98]}), ("no first target", {"first_self_share": None}),
                 ("counters one short", {"counts": {"dyn": 4 * n - 1, "static": 0}}), ("a static term", {"counts": {"dyn": 4 * n, "static": 1}}), ("no counters", {"counts": None}), ("two hand records", {"hand": [gh] * 2}), ("returned equals the static form", {"hand": [dict(gh, returned=4.2)] * 3}), ("returned equals neither form", {"hand": [dict(gh, returned=4.1)] * 3}), ("forms not apart", {"hand": [dict(gh, static=4.0005)] * 3}),
                 ("constant temperature", {"hand": [dict(gh, tau_min=.39)] * 3}), ("temperature above the formula", {"hand": [dict(gh, tau_max=.5)] * 3}), ("temperature below the formula", {"hand": [dict(gh, tau_min=.1)] * 3})):
    ok(f"smoke verdict: refuses {name}", not verdict(rec(**kw)))
d = os.path.join(tmp, "run"); os.makedirs(d); W = 4 * n; ER = {"overlay_sha256": M.OVL_SHA, "loss_file": os.path.realpath(OVF), "counts": {"dyn": W, "static": 0}, "compact_slimmed": []}


def ent(**kw):
    json.dump(dict(ER, **kw), open(os.path.join(d, "spt_entry.json"), "w")); return all(M.entry_check(d, W).values())


ok("entry record: the right record passes", ent())
for name, kw in (("another overlay", {"overlay_sha256": "0" * 64}), ("the worktree loss module", {"loss_file": os.path.join(WT, "loss_siglip2.py")}), ("one term short", {"counts": {"dyn": W - 1, "static": 0}}), ("a static term", {"counts": {"dyn": W, "static": 1}})):
    ok(f"entry record: refuses {name}", not ent(**kw))
os.remove(os.path.join(d, "spt_entry.json")); ok("entry record: refuses a missing record", not all(M.entry_check(d, W).values())); ok("entry record: refuses no run dir", not all(M.entry_check(None, W).values()))
shutil.rmtree(tmp)


def input_rec(**kw):
    e = lambda c, a0, a1: {"clean": {"tokens": c, "global": c}, "aug0": {"tokens": a0, "global": a0}, "aug1": {"tokens": a1, "global": a1}}
    r = {"first_batch": {"forwards": [{"eq": e(False, True, False)}, {"eq": e(False, False, True)}], "rows_clean_ne_aug0": {"tokens": 3, "global": 3}}, "forwards_per_batch_set": [2], "train_batches": n, "train_forwards": 2 * n, "rng_unchanged_by_probe": True, "revive_step_before_f1_f2_and_next_batch": [0, 1, 2]}
    r.update(kw); return r


ok("input verdict: the right record passes", all(M.input_judge(input_rec(), n).values()))
for name, kw in (("a third forward per batch", {"forwards_per_batch_set": [2, 3]}), ("a missing batch", {"train_batches": n - 1}), ("the probe moved the RNG", {"rng_unchanged_by_probe": False}), ("EMA counter not advancing", {"revive_step_before_f1_f2_and_next_batch": [0, 0, 1]})):
    ok(f"input verdict: refuses {name}", not all(M.input_judge(input_rec(**kw), n).values()))

# 7. the entry refuses, before making any directory
FAKE = "/data/yschoi/gdna_fixedh_route/spt_refusal_check_must_not_exist"; ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", GDNA_NUM_SEMANTIC_PARTS="5"); ENV.pop("PYTHONPATH", None); ARGS = ["--route", FAKE, "--", "train_siglip2.py", "--no-post_eval_compositional"]
td = tempfile.mkdtemp(); os.makedirs(os.path.join(td, "overlay")); shutil.copy(ENTRY, td); open(os.path.join(td, "overlay", "loss_siglip2.py"), "w").write(new + "# changed\n")
r = subprocess.run([PY, os.path.join(td, "storage_entry.py")] + ARGS, env=ENV, capture_output=True, text=True, cwd=td)
ok("entry refuses a changed overlay", r.returncode != 0 and "overlay changed" in r.stderr, r.stderr[-120:])
code = f"import sys, runpy; sys.path.insert(0, {WT!r}); import loss_siglip2; sys.argv = [{ENTRY!r}] + {ARGS!r}; runpy.run_path({ENTRY!r}, run_name='__main__')"
r = subprocess.run([PY, "-c", code], env=ENV, capture_output=True, text=True, cwd=td)
ok("entry refuses a loss module imported from the worktree", r.returncode != 0 and "the loss module is not the overlay" in r.stderr, r.stderr[-160:])
ok("no directory was made by the refusals", not os.path.exists(FAKE))
shutil.rmtree(td)
print("\n" + ("ALL EXPECTATIONS HELD" if not fails else "FAILED: " + str(fails))); sys.exit(1 if fails else 0)
