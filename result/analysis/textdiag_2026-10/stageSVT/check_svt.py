"""SVT offline checks (2026-11-07; from stagePDS/check_pds.py). No scorer, no trainer, no GPU. Each check can fail:
1. Every generated command is re-read and compared with its parent, token by token.
2. The args check accepts each arm's change and refuses each single deviation, on the three real CURRENT args. The parents really carry the facts the separation rests on.
3. The summary is replayed on the real PDS outputs: the screen must equal the stored verdict, SVPD − SV must be zero when SV is the SVPD output, SV − NDT zero and share 1 when both are, broken inputs must give INCOMPLETE.
4. On the real loss method: the static term equals a hand computation; CURRENT's form differs from it (positive control); the flag changes local slots only; the soft term ignores the dynamic inputs and equals a hand computation; at a tiny temperature it equals NDT's term.
5. The plan probe on the real model with a synthetic CLIP: Plan Detach off shows a plan gradient, on shows none.
6. The path verdict refuses records of the wrong branch, including each single wrong field."""
import contextlib, importlib.util, io, json, os, shlex, shutil, sys, tempfile, types
WT = "/home/yschoi/gdna_textdiag"; sys.path.insert(0, WT)
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); PDSD = os.path.join(TD, "stagePDS"); V6 = os.path.join(TD, "stageV6"); sys.path.insert(0, HERE)
s = importlib.util.spec_from_file_location("summarize_svt", os.path.join(HERE, "summarize_svt.py")); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
S = M.S; fails = []


def ok(n, c, note=""):
    print(f"{'ok  ' if c else 'FAIL'} {n} {note}"); (c) or fails.append(n)


# 1. commands
CUR = {"coco": "cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s42.cmd", "nus": "cmds_v6f/td1_nus_V6fK64apG0PS_N9_s42.cmd", "flickr": "cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd"}
TAGS = {"coco": "td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42", "nus": "td1_nus_V6fK64apG0PS{a}_N9_s42", "flickr": "td1_flickr_V6fK64apG0PS{a}_N9_s42"}
SV = ["--cibhash_local_target", "axis_soft", "--cibhash_local_target_tau", "0.1"]; DYN = "--cibhash_dynamic_tau"


def val(t, k):
    return t[t.index(k) + 1]


def retag(t, tag):
    t = list(t); t[t.index("--tag") + 1] = tag; return t


for ds, rel in CUR.items():
    base = shlex.split(open(os.path.join(V6, rel)).read())[2:]
    ok(f"{ds}: CURRENT has the flag once and skip_global once", base.count(DYN) == 1 and base.count("--cibhash_dynamic_tau_skip_global") == 1)
    for arm in M.ARMS:
        tag = TAGS[ds].format(a=arm); full = shlex.split(open(os.path.join(HERE, "cmds", tag + ".cmd")).read()); i = full.index("train_siglip2.py"); pre, t = full[:i], full[i + 1:]
        ok(f"{tag}: storage entry and the svt /data route", os.path.basename(pre[1]) == "storage_entry.py" and val(pre, "--route") == "/data/yschoi/gdna_fixedh_route/svt")
        want = retag(base, tag) + SV if arm == "SV" else [x for x in retag(base, tag) if x != DYN]
        ok(f"{tag}: differs from CURRENT only by tag and this arm's single change", t == want)
        ok(f"{tag}: no Plan Detach, text target unchanged, other dynamic flags kept", "--routing_plan_detach_pool" not in t and "--text_hash_ntxent_target" not in t and "--cibhash_dynamic_tau_skip_global" in t and "--ntxent_dynamic_tau" in t and (DYN in t) == (arm == "SV"))
        ok(f"{tag}: unsupervised, no gumbel, 5 slots, seed 42", val(t, "--hash_target_mode") == "siglip_cos" and "--no_gumbel_softmax" in t and val(t, "--num_semantic_parts") == "5" and val(t, "--random_seed") == "42")
for arm in M.ARMS:
    t = shlex.split(open(os.path.join(HERE, "cmds", f"td1_flickr_V6fK64apG0PS{arm}SMK_s42.cmd")).read())
    ok(f"{arm} smoke: two epochs with eval on both", val(t, "--stop_after_epoch") == "1" and val(t, "--eval_every") == "1" and (DYN in t) == (arm == "SV") and (("--cibhash_local_target" in t) == (arm == "SV")))
runner = open(os.path.join(HERE, "run_svt.sh")).read()
ok("runner reads no official or terminal path", not any(x in runner for x in ("stageT", "APPROVAL_FILE", "official", "test_coco")))
ok("runner keeps hash 0 on the decoder", "env PYTHONHASHSEED=0" in runner and "[hash] PYTHONHASHSEED=0" in runner)
ok("runner counts 6 cells' scorers and decoders", "of 6" in runner and "(budget 6)" in runner and runner.count("for arm in SV NDT") == 4)
ok("the six cells start on six GPUs, none queued", "$(tag coco $arm) 10800 &" in runner and "$(tag $ds $arm) 3600 &" in runner and "lane" not in runner)
ok("no comparator rescoring", "PDT" not in runner and "jobs_pdt" not in runner)
ok("the smoke runs both arms under both probes", 'for a in SV NDT; do T=$(SMK $a)' in runner and "$O/path_probe.py --arm $a" in runner and "stageV1/smoke_probe.py --expect aug0" in runner and "stagePCM" not in runner)
mon = open(os.path.join(HERE, "monitor_svt.sh")).read()
ok("monitor watches this stage's status and processes", "runs/svt_cells.status" in mon and "SV_N|NDT_N|SVSMK|NDTSMK|stageSVT/out/" in mon and "gdna_fixedh_route/svt" in mon)

# 2. args check against the three real CURRENT args
for g in ("coco_T10W15", "nus_base", "flickr25k_base"):
    p = S.args_of(S.parent_dir(g)); only = S.ONLY_NEW[g]
    ok(f"{g}: parent has the facts the separation rests on", p.get("cibhash_dynamic_tau") == "True" and p.get("cibhash_dynamic_tau_skip_global") == "True" and p.get("cibhash_dynamic_tau_space") == "raw" and p.get("cibhash_temperature") == "0.3" and p.get("cibhash_dynamic_tau_alpha") == "0.3" and p.get("cibhash_ntxent_source") == "visual_token" and p.get("cibhash_path", "text") == "text" and p.get("cibhash_local_target") == "instance" and p.get("text_hash_ntxent_target") == "instance" and p.get("routing_plan_detach_pool", only.get("routing_plan_detach_pool")) == "False")
    for arm in M.ARMS:
        M.CUR["arm"] = arm; a = dict(p); a.update(only); a.update(M.FLAGS[arm]); a.update(tag="x", date="x", save_result_path="x", save_log_path="x", save_model_state_path="x")
        ok(f"{g} {arm}: the pre-registered change is accepted", not S.args_bad(a, p, S.PATHS, only), str(S.args_bad(a, p, S.PATHS, only)))
        sv = arm == "SV"
        for k, v in (("routing_plan_detach_pool", "True"), ("routing_key_source", "packed_dense"), ("routing_space", "clip_dense"), ("sinkhorn_epsilon_init", "0.15"), ("lambda_wasserstein", "0.01"), ("hash_target_mode", "jaccard"), ("random_seed", "43"),
                     ("cibhash_dynamic_tau", "False" if sv else "True"), ("cibhash_dynamic_tau_skip_global", "False"), ("cibhash_dynamic_tau_alpha", "0.9"), ("cibhash_temperature", "0.2"), ("cibhash_local_target", "instance" if sv else "axis_soft"), ("cibhash_local_target_tau", "0.2" if sv else "0.1"),
                     ("text_hash_ntxent_target", "axis_soft"), ("text_hash_ntxent_target_tau", "0.1"), ("ntxent_dynamic_tau", "False")):
            b = dict(a); b[k] = v; ok(f"{g} {arm}: refuses {k}={v}", bool(S.args_bad(b, p, S.PATHS, only)))

# 3. replay on the real PDS outputs
stored = json.load(open(os.path.join(PDSD, "summary_pds.json"))); PT = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42", "nus_base": "td1_nus_V6fK64apG0PS{a}_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PS{a}_N9_s42"}
ORIG = dict(cell_rc0=S.cell_rc0, run_dir=S.run_dir)


def replay(mapping):
    tmp = tempfile.mkdtemp()
    for a, b in mapping.items():
        shutil.copytree(os.path.join(PDSD, "out", b), os.path.join(tmp, a), ignore=shutil.ignore_patterns("*.pth")); M.TAG[a] = {g: PT[g].format(a=b) for g in M.GROUPS}
    M.OUT = tmp; S.OUT = tmp; M.HERE = tmp; S.cell_rc0 = lambda t: True; S.run_dir = lambda t: None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            M.main()
    except SystemExit as e:
        ok(f"replay {mapping}: complete on real outputs (exit 0)", e.code == 0, str(e.code))
    return tmp, json.load(open(os.path.join(tmp, "summary_svt.json"))), open(os.path.join(tmp, "SUMMARY_SVT.md")).read()


ZERO = "mAP +0.0000; U/N +0.0000; pair +0.0%; P(collision given no shared label) +0.0%; S4 +0.0000"
tmp, out, txt = replay({"SV": "SVPD", "NDT": "STPD"})
for g in M.GROUPS:
    for a, b in (("SV", "SVPD"), ("NDT", "STPD")):
        ok(f"{g} {a}: screen equals the stored {b} verdict", out[g][a]["criteria"] == stored[g][b]["criteria"] and out[g][a]["advance"] == stored[g][b]["advance"] and out[g][a]["gate"] == stored[g][b]["gate"])
    c, sv, nd = out[g]["SV"]["c"]["pair"], out[g]["SV"]["d"]["pair"], out[g]["NDT"]["d"]["pair"]
    ok(f"{g}: pair share equals the hand formula", out[g]["share"]["pair"] == (None if sv >= c else (c - nd) / (c - sv)), str(out[g]["share"]))
ok("SVPD − SV is zero when SV is the SVPD output", txt.count("(adding Plan Detach to the soft visual target).** " + ZERO) == 3)
ok("SV − NDT and the share are printed on every dataset", txt.count("**SV − NDT") == 3 and txt.count("**Separating reading") == 3)
ok("SV − NDT is not zero when the arms differ", ("instance -> soft target).** " + ZERO) not in txt)
ok("PD column and line only on NUS and Flickr", "| reading | CURRENT | SVPD | SV | NDT |" in txt.split("## nus_base")[0] and "| reading | CURRENT | PD | SVPD | SV | NDT |" in txt and txt.count("**PD vs CURRENT") == 2)
ok("the no-label probability is printed in the table on every dataset", txt.count("| P(collision given no shared label) |") == 3)
ok("a failing screen is printed as FAIL", "-> FAIL." in txt)
lp = os.path.join(tmp, "SV", "decoding", "nus_base_s42.log"); t = open(lp).read(); open(lp, "w").write(t.split("\n", 1)[1]); S.ARM = "SV"; S.TAG = M.TAG["SV"]
ok("fault INCOMPLETE: decoder without the hash-0 line", bool(S.cell("nus_base")["missing"]))
jp = os.path.join(tmp, "NDT", "mideval", "coco_T10W15_s42.json"); os.remove(jp); S.ARM = "NDT"; S.TAG = M.TAG["NDT"]
ok("fault INCOMPLETE: missing mideval output", bool(S.cell("coco_T10W15")["missing"]))
shutil.rmtree(tmp)
tmp, out, txt = replay({"SV": "SVPD", "NDT": "SVPD"})
ok("SV − NDT is zero and the share is 1 when both arms are the same output", txt.count("instance -> soft target).** " + ZERO) == 3 and all(out[g]["share"]["pair"] in (None, 1.0) for g in M.GROUPS) and any(out[g]["share"]["pair"] == 1.0 for g in M.GROUPS))
shutil.rmtree(tmp)
ok("share: hand values", M.share(10, 8, 6) == .5 and M.share(10, 11, 6) == -.25 and M.share(10, 8, 10) is None and M.share(10, 8, 12) is None)
ok("share text: the four pre-registered readings", "at least half" in M.share_text(.5) and "target step" in M.share_text(.49) and "does not lower" in M.share_text(0.0) and "nothing to separate" in M.share_text(None))

# 6. path verdict: right records pass, wrong records fail
tmp = tempfile.mkdtemp(); os.makedirs(os.path.join(tmp, "smoke_probe")); M.OUT = tmp
good_plan = [{"flag": False, "plan_requires_grad": True, "tokens_requires_grad": True, "grad_norm": 5.0}] * 2; n = M.P.SMOKE_BATCHES


def rec(arm, **kw):
    sv = arm == "SV"
    r = {"plan": good_plan, "local_calls": {"grad": n, "nograd": 0}, "local_targets": ["axis_soft" if sv else "instance"], "local_taus": [0.1 if sv else 0.2], "use_dyn": [sv], "alpha": [0.3 if sv else 0.0], "skip_global": [True],
         "centred_calls": {"grad": n if sv else 0, "nograd": 0}, "text_target": "instance", "text_tau": 0.2, "first_self_share": [.9, .75, .5, .8] if sv else None, "first_shape": [64, 5, 512] if sv else None}
    r.update(kw); return r


def verdict(arm, r):
    json.dump(r, open(os.path.join(tmp, "smoke_probe", "t.path.json"), "w"))
    with contextlib.redirect_stdout(io.StringIO()):
        return all(M.path_check(arm, "t").values())


for arm in M.ARMS:
    sv = arm == "SV"
    ok(f"path verdict {arm}: the right record passes", verdict(arm, rec(arm)))
    for name, kw in (("Plan Detach on", {"plan": [dict(good_plan[0], flag=True)] * 2}), ("no plan gradient", {"plan": [dict(good_plan[0], grad_norm=None)] * 2}), ("zero plan gradient", {"plan": [dict(good_plan[0], grad_norm=0.0)] * 2}), ("one plan record", {"plan": good_plan[:1]}),
                     ("a train call missing", {"local_calls": {"grad": n - 1, "nograd": 0}}), ("a call without grad", {"local_calls": {"grad": n, "nograd": 1}}), ("wrong target", {"local_targets": ["instance" if sv else "axis_soft"]}), ("mixed targets", {"local_targets": ["instance", "axis_soft"]}),
                     ("wrong target temperature", {"local_taus": [0.2 if sv else 0.1]}), ("dynamic inputs flipped", {"use_dyn": [not sv]}), ("wrong alpha", {"alpha": [0.0 if sv else 0.3]}), ("slot 0 dynamic", {"skip_global": [False]}), ("text target soft", {"text_target": "axis_soft"}),
                     ("a centring call off by one", {"centred_calls": {"grad": (n if sv else 0) + 1, "nograd": 0}}), ("a centring call without grad", {"centred_calls": {"grad": n if sv else 0, "nograd": 1}})):
        ok(f"path verdict {arm}: refuses {name}", not verdict(arm, rec(arm, **kw)))
ok("path verdict SV: refuses a one-hot first target", not verdict("SV", rec("SV", first_self_share=[1.0, .999, .99, .98])))
ok("path verdict SV: refuses no first target", not verdict("SV", rec("SV", first_self_share=None)))
shutil.rmtree(tmp)


def input_rec(**kw):
    e = lambda c, a0, a1: {"clean": {"tokens": c, "global": c}, "aug0": {"tokens": a0, "global": a0}, "aug1": {"tokens": a1, "global": a1}}
    r = {"first_batch": {"forwards": [{"eq": e(False, True, False)}, {"eq": e(False, False, True)}], "rows_clean_ne_aug0": {"tokens": 3, "global": 3}}, "forwards_per_batch_set": [2], "train_batches": n, "train_forwards": 2 * n, "rng_unchanged_by_probe": True, "revive_step_before_f1_f2_and_next_batch": [0, 1, 2]}
    r.update(kw); return r


ok("input verdict: the right record passes", all(M.input_judge(input_rec(), n).values()))
sw = input_rec(); sw["first_batch"]["forwards"][0]["eq"]["clean"] = {"tokens": True, "global": True}; sw["first_batch"]["forwards"][0]["eq"]["aug0"] = {"tokens": False, "global": False}
ok("input verdict: refuses a clean first forward", not all(M.input_judge(sw, n).values()))
for name, kw in (("a third forward per batch", {"forwards_per_batch_set": [2, 3]}), ("a missing batch", {"train_batches": n - 1}), ("the probe moved the RNG", {"rng_unchanged_by_probe": False}), ("EMA counter not advancing", {"revive_step_before_f1_f2_and_next_batch": [0, 0, 1]})):
    ok(f"input verdict: refuses {name}", not all(M.input_judge(input_rec(**kw), n).values()))

# 4. the three temperature and target forms on the real loss method
import loss_siglip2                                           # noqa: E402
fn = loss_siglip2.DNACodonHashLoss._loss_cibhash_visual_per_codebook; slf = types.SimpleNamespace()
g = torch.Generator().manual_seed(3); B, Mm, D, Dt, Tv, Al = 6, 5, 8, 16, .3, .3
v1, v2 = torch.randn(B, Mm, D, generator=g), torch.randn(B, Mm, D, generator=g); ax = F.normalize(torch.randn(B, Mm, Dt, generator=g), dim=-1); ttp, ttp2 = torch.randn(B, Mm, Dt, generator=g), torch.randn(B, Mm, Dt, generator=g)


def hand(tau=None):
    """Static temperature on every slot; local target instance (tau None) or soft at tau."""
    terms = []
    for m in range(Mm):
        v = F.normalize(torch.cat([v1[:, m], v2[:, m]]), dim=-1); eye = torch.eye(2 * B, dtype=torch.bool); lo = (v @ v.T / Tv).masked_fill(eye, -1e9)
        if m == 0 or tau is None:
            terms.append(F.cross_entropy(lo, torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]))); continue
        t = torch.cat([ax[:, m], ax[:, m]]); tg = torch.softmax((t @ t.T).masked_fill(eye, -1e9) / tau, dim=1); terms.append(-(tg * F.log_softmax(lo, dim=1)).sum(1).mean())
    return float(torch.stack(terms).mean())


def L(**k):
    return float(fn(slf, v1, v2, temperature=Tv, **k)[0])


cur = L(text_part_raw=ttp, dynamic_tau_alpha=Al, dynamic_tau_skip_global=True); ndt = L(text_part_raw=None, dynamic_tau_alpha=0.0, dynamic_tau_skip_global=True); soft = dict(local_target="axis_soft", local_target_tau=.1, axis_text=ax)
ok("NDT form equals the static hand computation", abs(ndt - hand()) < 1e-5, f"{ndt:.6f} {hand():.6f}")
ok("positive control: CURRENT form differs from NDT form", abs(cur - ndt) > 1e-4, f"{cur:.6f} {ndt:.6f}")
ok("positive control: CURRENT form depends on the caption input", abs(L(text_part_raw=ttp2, dynamic_tau_alpha=Al, dynamic_tau_skip_global=True) - cur) > 1e-4)
gc, gn = L(text_part_raw=ttp, dynamic_tau_alpha=Al, dynamic_tau_skip_global=True, local_target="none"), L(text_part_raw=None, dynamic_tau_alpha=0.0, dynamic_tau_skip_global=True, local_target="none")
ok("slot 0 is the same with and without the flag when skip_global is on", abs(gc - gn) < 1e-7, f"{gc:.7f} {gn:.7f}")
ok("positive control: without skip_global slot 0 does change", abs(L(text_part_raw=ttp, dynamic_tau_alpha=Al, dynamic_tau_skip_global=False, local_target="none") - gn) > 1e-5)
sv1, sv2 = L(text_part_raw=ttp, dynamic_tau_alpha=Al, dynamic_tau_skip_global=True, **soft), L(text_part_raw=ttp2, dynamic_tau_alpha=Al, dynamic_tau_skip_global=True, **soft)
ok("SV form ignores the dynamic inputs (same value with other captions, and with none)", abs(sv1 - sv2) < 1e-7 and abs(sv1 - L(text_part_raw=None, dynamic_tau_alpha=0.0, dynamic_tau_skip_global=True, **soft)) < 1e-7, f"{sv1:.7f} {sv2:.7f}")
ok("SV form equals the soft hand computation", abs(sv1 - hand(.1)) < 1e-5, f"{sv1:.6f} {hand(.1):.6f}")
ok("another target temperature gives another value", abs(sv1 - hand(.5)) > 1e-3)
ok("at a tiny target temperature SV form equals NDT form: the two arms differ only in the target", abs(L(text_part_raw=ttp, dynamic_tau_alpha=Al, dynamic_tau_skip_global=True, local_target="axis_soft", local_target_tau=1e-4, axis_text=ax) - ndt) < 1e-4)
ok("the soft target differs from the instance term at .1", abs(sv1 - ndt) > 1e-3)

# 5. the plan probe on the real model
import path_probe                                             # noqa: E402
from tests.test_train_routing_mode import _build, _forward, _inputs, _model_args  # noqa: E402
off, on = _build(_model_args(adapter_dropout=0.0), seed=0), _build(_model_args(adapter_dropout=0.0, routing_plan_detach_pool=True), seed=0); inp = _inputs(3)
r0, r1 = path_probe.plan_record(off, _forward(off, inp, with_text=True)), path_probe.plan_record(on, _forward(on, inp, with_text=True))
ok("without Plan Detach the probe sees a plan gradient", r0["flag"] is False and r0["plan_requires_grad"] and r0["tokens_requires_grad"] and (r0["grad_norm"] or 0.0) > 0, str(r0))
ok("positive control: with Plan Detach the probe sees none", r1["flag"] is True and r1["plan_requires_grad"] and r1["tokens_requires_grad"] and r1["grad_norm"] in (None, 0.0), str(r1))
ax2 = F.normalize(torch.randn(64, 5, 32, generator=g), dim=-1); sh = path_probe.target_self_share(ax2, .1)
ok("self-share helper: 4 axes, finite, in (1 / B, 1]", len(sh) == 4 and all(1 / 64 < x <= 1 for x in sh), str(sh))
print("\n" + (f"ALL EXPECTATIONS HELD" if not fails else "FAILED: " + str(fails))); sys.exit(1 if fails else 0)
