"""PDS offline checks (2026-11-07). No scorer, no trainer, no GPU. Each check can fail:
1. Every generated command is re-read and compared with its parent.
2. The args check accepts each arm's change and refuses each single deviation, on the three real CURRENT args.
3. The summary is replayed on the real PCM outputs: the screen must equal the stored PCM verdict, PPD − PCM1 must be zero when PPD is the PCM1 output, and broken inputs must give INCOMPLETE.
4. The soft visual target on the real loss method equals a hand computation; another temperature differs; at a tiny temperature with distinct captions it equals the instance term.
5. The plan probe on the real model with a synthetic CLIP: Plan Detach off shows a plan gradient (positive control), on shows none.
6. The soft-branch verdict refuses probe records of the wrong branch."""
import contextlib, importlib.util, io, json, os, shlex, shutil, sys, tempfile, types
WT = "/home/yschoi/gdna_textdiag"; sys.path.insert(0, WT)
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); PCM = os.path.join(TD, "stagePCM"); V6 = os.path.join(TD, "stageV6"); sys.path.insert(0, HERE)
s = importlib.util.spec_from_file_location("summarize_pds", os.path.join(HERE, "summarize_pds.py")); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
S = M.S; fails = []


def ok(n, c, note=""):
    print(f"{'ok  ' if c else 'FAIL'} {n} {note}"); (c) or fails.append(n)


# 1. commands
CUR = {"coco": "cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s42.cmd", "nus": "cmds_v6f/td1_nus_V6fK64apG0PS_N9_s42.cmd", "flickr": "cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd"}
TAGS = {"coco": "td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42", "nus": "td1_nus_V6fK64apG0PS{a}_N9_s42", "flickr": "td1_flickr_V6fK64apG0PS{a}_N9_s42"}
PD = ["--routing_plan_detach_pool"]; SV = ["--cibhash_local_target", "axis_soft", "--cibhash_local_target_tau", "0.1"]; ST = ["--text_hash_ntxent_target", "axis_soft", "--text_hash_ntxent_target_tau", "0.1"]
FL = {"PPD": PD, "SVPD": PD + SV, "STPD": PD + ST, "SBPD": PD + SV + ST}


def val(t, k):
    return t[t.index(k) + 1]


for ds, rel in CUR.items():
    base = shlex.split(open(os.path.join(V6, rel)).read())[2:]
    for arm in M.ARMS:
        tag = TAGS[ds].format(a=arm); full = shlex.split(open(os.path.join(HERE, "cmds", tag + ".cmd")).read()); i = full.index("train_siglip2.py"); pre, t = full[:i], full[i + 1:]
        ok(f"{tag}: route is the pds /data route", val(pre, "--route") == "/data/yschoi/gdna_fixedh_route/pds")
        ok(f"{tag}: entry", os.path.basename(pre[1]) == ("pcm_entry.py" if arm == "PPD" else "storage_entry.py") and (arm != "PPD" or (val(pre, "--mode") == "p1" and os.path.basename(val(pre, "--relation")).startswith("pcm_rel_"))))
        d = {base[j - 1]: t[j] for j in range(len(base)) if base[j] != t[j]}
        ok(f"{tag}: differs from CURRENT only by tag and this arm's flags", d == {"--tag": tag} and t[len(base):] == FL[arm], str(d))
        ok(f"{tag}: trainable routing, keys and epsilons as CURRENT", "--routing_space" not in t and "--patch_value_source" not in t and val(t, "--routing_key_source") == "packed_residual" and val(t, "--sinkhorn_epsilon_init") == val(base, "--sinkhorn_epsilon_init") and val(t, "--sinkhorn_epsilon_final") == val(base, "--sinkhorn_epsilon_final"))
        ok(f"{tag}: unsupervised, no gumbel, 5 slots, seed 42", val(t, "--hash_target_mode") == "siglip_cos" and "--no_gumbel_softmax" in t and val(t, "--num_semantic_parts") == "5" and val(t, "--random_seed") == "42")
for arm in M.ARMS:
    t = shlex.split(open(os.path.join(HERE, "cmds", f"td1_flickr_V6fK64apG0PS{arm}SMK_s42.cmd")).read())
    ok(f"{arm} smoke: two epochs with eval on both, the arm's flags", val(t, "--stop_after_epoch") == "1" and val(t, "--eval_every") == "1" and all(x in t for x in FL[arm]))
runner = open(os.path.join(HERE, "run_pds.sh")).read()
ok("runner reads no official or terminal path", not any(x in runner for x in ("stageT", "APPROVAL_FILE", "official", "test_coco")))
ok("runner keeps hash 0 on the decoder", "env PYTHONHASHSEED=0" in runner and "[hash] PYTHONHASHSEED=0" in runner)
ok("runner counts 12 cells' scorers and decoders", "of 12" in runner and "(budget 12)" in runner and runner.count("for arm in PPD SVPD STPD SBPD") == 3)
ok("the eight NUS and Flickr cells are in the two lanes, the four COCO cells on their own GPUs", "lane ${G[4]} PPD SVPD &" in runner and "lane ${G[5]} STPD SBPD &" in runner and "$(tag coco $arm) 10800 &" in runner)

# 2. args check against the three real CURRENT args
for g in ("coco_T10W15", "nus_base", "flickr25k_base"):
    p = S.args_of(S.parent_dir(g)); only = S.ONLY_NEW[g]
    for arm in M.ARMS:
        M.CUR["arm"] = arm; a = dict(p); a.update(only); a.update(M.FLAGS[arm]); a.update(tag="x", date="x", save_result_path="x", save_log_path="x", save_model_state_path="x")
        ok(f"{g} {arm}: the pre-registered change is accepted", not S.args_bad(a, p, S.PATHS, only), str(S.args_bad(a, p, S.PATHS, only)))
        for k, v in (("routing_plan_detach_pool", "False"), ("routing_key_source", "packed_dense"), ("routing_space", "clip_dense"), ("sinkhorn_epsilon_init", "0.15"), ("lambda_wasserstein", "0.01"), ("hash_target_mode", "jaccard"), ("random_seed", "43")):
            b = dict(a); b[k] = v; ok(f"{g} {arm}: refuses {k}={v}", bool(S.args_bad(b, p, S.PATHS, only)))
        for k, v in (("cibhash_local_target", "instance" if "cibhash_local_target" in M.FLAGS[arm] else "axis_soft"), ("text_hash_ntxent_target", "instance" if "text_hash_ntxent_target" in M.FLAGS[arm] else "axis_soft")):
            b = dict(a); b[k] = v; ok(f"{g} {arm}: refuses {k}={v}", bool(S.args_bad(b, p, S.PATHS, only)))
        for k in ("cibhash_local_target_tau", "text_hash_ntxent_target_tau"):
            b = dict(a); b[k] = "0.2" if k in M.FLAGS[arm] else "0.1"; ok(f"{g} {arm}: refuses {k}={b[k]}", bool(S.args_bad(b, p, S.PATHS, only)))
    ok(f"{g}: parent was instance targets, no plan detach", p.get("cibhash_local_target") == "instance" and p.get("text_hash_ntxent_target") == "instance" and p.get("routing_plan_detach_pool", only.get("routing_plan_detach_pool")) == "False")

# 3. replay on the real PCM outputs
tmp = tempfile.mkdtemp(); stored = json.load(open(os.path.join(PCM, "summary_pcm.json"))); PT = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42", "nus_base": "td1_nus_V6fK64apG0PS{a}_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PS{a}_N9_s42"}
MAP = {"PPD": "PCM1", "SVPD": "PCM0", "STPD": "PCM0", "SBPD": "PCM1"}
for a, b in MAP.items():
    shutil.copytree(os.path.join(PCM, "out", b), os.path.join(tmp, a), ignore=shutil.ignore_patterns("*.pth")); M.TAG[a] = {g: PT[g].format(a=b) for g in M.GROUPS}
shutil.copytree(os.path.join(PCM, "out", "PCM0"), os.path.join(tmp, "PDT"), ignore=shutil.ignore_patterns("*.pth", "coco_T10W15*"))
M.OUT = tmp; S.OUT = tmp; M.HERE = tmp; S.cell_rc0 = lambda t: True; S.run_dir = lambda t: None
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        M.main()
except SystemExit as e:
    ok("complete on real outputs (exit 0)", e.code == 0, str(e.code))
out = json.load(open(os.path.join(tmp, "summary_pds.json")))
for g in M.GROUPS:
    for a, b in MAP.items():
        ok(f"{g} {a}: screen equals the stored {b} verdict", out[g][a]["criteria"] == stored[g][b]["criteria"] and out[g][a]["advance"] == stored[g][b]["advance"] and out[g][a]["gate"] == stored[g][b]["gate"])
txt = open(os.path.join(tmp, "SUMMARY_PDS.md")).read()
ok("PPD − PCM1 is zero when PPD is the PCM1 output", txt.count("mAP +0.0000; U/N +0.0000; pair +0.0%; S4 +0.0000") >= 3)
ok("PPD − PFK is printed on every dataset", txt.count("**PPD − PFK") == 3)
ok("soft − PD is printed on NUS and Flickr only", txt.count("**SVPD − PD") == 2 and txt.count("**SBPD − PD") == 2)
ok("PD column is absent on COCO", "| reading | CURRENT | PCM1 | PFK | PPD |" in txt.split("## nus_base")[0] and "| reading | CURRENT | PCM1 | PFK | PD | PPD |" in txt)
ok("a failing screen is printed as FAIL", "-> FAIL." in txt)
lp = os.path.join(tmp, "PPD", "decoding", "nus_base_s42.log"); t = open(lp).read(); open(lp, "w").write(t.split("\n", 1)[1]); S.ARM = "PPD"; S.TAG = M.TAG["PPD"]
ok("fault INCOMPLETE: decoder without the hash-0 line", bool(S.cell("nus_base")["missing"]))
jp = os.path.join(tmp, "SVPD", "mideval", "coco_T10W15_s42.json"); os.remove(jp); S.ARM = "SVPD"; S.TAG = M.TAG["SVPD"]
ok("fault INCOMPLETE: missing mideval output", bool(S.cell("coco_T10W15")["missing"]))

# 6. soft-branch verdict: right records pass, wrong records fail (uses the temporary OUT)
os.makedirs(os.path.join(tmp, "smoke_probe"), exist_ok=True)
good_plan = [{"flag": True, "plan_requires_grad": True, "tokens_requires_grad": True, "grad_norm": None}] * 2


def rec(arm, **kw):
    sv, st = arm in ("SVPD", "SBPD"), arm in ("STPD", "SBPD"); n = 140
    r = {"plan": good_plan, "local_calls": n, "local_targets": ["axis_soft" if sv else "instance"], "local_taus": [0.1 if sv else 0.2], "centred_calls": n * (int(sv) + int(st)) + (16 if st else 0), "text_target": "axis_soft" if st else "instance", "text_tau": 0.1 if st else 0.2, "first_self_share": [.9, .75, .5, .8], "first_shape": [64, 5, 512]}
    r.update(kw); return r


def verdict(arm, r):
    json.dump(r, open(os.path.join(tmp, "smoke_probe", "t.path.json"), "w"))
    with contextlib.redirect_stdout(io.StringIO()):
        return all(M.path_check(arm, "t").values())


for arm in ("SVPD", "STPD", "SBPD"):
    ok(f"path verdict {arm}: the right record passes", verdict(arm, rec(arm)))
    for name, kw in (("no branch ran", {"centred_calls": 0}), ("a call count off by one", {"centred_calls": rec(arm)["centred_calls"] + 1}), ("one-hot target", {"first_self_share": [1.0, .999, .99, .98]}), ("a plan gradient is present", {"plan": [dict(good_plan[0], grad_norm=.5)] * 2}), ("flag off", {"plan": [dict(good_plan[0], flag=False)] * 2}), ("wrong tau", {"local_taus": [0.2 if arm != "STPD" else 0.1]}),
                     ("wrong visual target", {"local_targets": ["instance" if arm != "STPD" else "axis_soft"]}), ("wrong text target", {"text_target": "instance" if arm != "SVPD" else "axis_soft"})):
        ok(f"path verdict {arm}: refuses {name}", not verdict(arm, rec(arm, **kw)))
ok("path verdict PPD: refuses a plan gradient", not verdict("PPD", {"plan": [dict(good_plan[0], grad_norm=.5)] * 2}))
shutil.rmtree(tmp)

# 4. the soft visual target on the real loss method
import loss_siglip2                                           # noqa: E402
fn = loss_siglip2.DNACodonHashLoss._loss_cibhash_visual_per_codebook; slf = types.SimpleNamespace()
g = torch.Generator().manual_seed(3); B, Mm, D, Dt, Tv = 6, 5, 8, 16, .3
v1, v2 = torch.randn(B, Mm, D, generator=g), torch.randn(B, Mm, D, generator=g); ax = F.normalize(torch.randn(B, Mm, Dt, generator=g), dim=-1)


def hand(tau):
    terms = []
    for m in range(Mm):
        v = F.normalize(torch.cat([v1[:, m], v2[:, m]]), dim=-1); eye = torch.eye(2 * B, dtype=torch.bool); lo = (v @ v.T / Tv).masked_fill(eye, -1e9)
        if m == 0:
            terms.append(F.cross_entropy(lo, torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]))); continue
        t = torch.cat([ax[:, m], ax[:, m]]); tg = torch.softmax((t @ t.T).masked_fill(eye, -1e9) / tau, dim=1); terms.append(-(tg * F.log_softmax(lo, dim=1)).sum(1).mean())
    return torch.stack(terms).mean()


real = fn(slf, v1, v2, temperature=Tv, local_target="axis_soft", local_target_tau=.1, axis_text=ax)[0]
ok("soft visual target equals the hand computation", abs(float(real) - float(hand(.1))) < 1e-5, f"{float(real):.6f} {float(hand(.1)):.6f}")
ok("another temperature gives another value", abs(float(real) - float(hand(.5))) > 1e-3)
ok("a tiny temperature with distinct captions equals the instance term", abs(float(fn(slf, v1, v2, temperature=Tv, local_target="axis_soft", local_target_tau=1e-4, axis_text=ax)[0]) - float(fn(slf, v1, v2, temperature=Tv)[0])) < 1e-4)
ok("the soft target differs from the instance term at .1", abs(float(real) - float(fn(slf, v1, v2, temperature=Tv)[0])) > 1e-3)

# 5. the plan probe on the real model
import path_probe                                             # noqa: E402
from tests.test_train_routing_mode import _build, _forward, _inputs, _model_args  # noqa: E402
off, on = _build(_model_args(adapter_dropout=0.0), seed=0), _build(_model_args(adapter_dropout=0.0, routing_plan_detach_pool=True), seed=0); inp = _inputs(3)
r0, r1 = path_probe.plan_record(off, _forward(off, inp, with_text=True)), path_probe.plan_record(on, _forward(on, inp, with_text=True))
ok("positive control: without Plan Detach the probe sees a plan gradient", r0["flag"] is False and r0["plan_requires_grad"] and r0["tokens_requires_grad"] and (r0["grad_norm"] or 0.0) > 0, str(r0))
ok("with Plan Detach the probe sees none, and the plan keeps its own gradient", r1["flag"] is True and r1["plan_requires_grad"] and r1["tokens_requires_grad"] and r1["grad_norm"] in (None, 0.0), str(r1))
ax2 = F.normalize(torch.randn(64, 5, 32, generator=g), dim=-1); sh = path_probe.target_self_share(ax2, .1)
ok("self-share helper: 4 axes, finite, in (1 / B, 1]", len(sh) == 4 and all(1 / 64 < x <= 1 for x in sh), str(sh))
print("\n" + ("ALL EXPECTATIONS HELD" if not fails else "FAILED: " + str(fails))); sys.exit(1 if fails else 0)
