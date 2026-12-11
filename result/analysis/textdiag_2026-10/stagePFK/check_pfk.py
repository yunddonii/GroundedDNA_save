"""PFK offline checks (2026-11-06). No scorer, no trainer, no GPU. Replays summarize_pfk.py on the real PCM outputs (PCM0 stands in for FK, PCM1 for PFK): the screen must equal the stored PCM verdict, PFK − PCM1 must be zero,
and broken inputs must give INCOMPLETE. The frozen-key args check must accept the pre-registered change and refuse each single deviation. Every generated command is re-read and compared with its parent."""
import contextlib, importlib.util, io, json, os, shlex, shutil, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); PCM = os.path.join(TD, "stagePCM"); V6 = os.path.join(TD, "stageV6")
s = importlib.util.spec_from_file_location("summarize_pfk", os.path.join(HERE, "summarize_pfk.py")); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
S = M.S; fails = []


def ok(n, c, note=""):
    print(f"{'ok  ' if c else 'FAIL'} {n} {note}"); (c) or fails.append(n)


# 1. commands
CUR = {"coco": "cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s42.cmd", "nus": "cmds_v6f/td1_nus_V6fK64apG0PS_N9_s42.cmd", "flickr": "cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd"}
TAGS = {"coco": "td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42", "nus": "td1_nus_V6fK64apG0PS{a}_N9_s42", "flickr": "td1_flickr_V6fK64apG0PS{a}_N9_s42"}
EXP = {"coco": ("0.15", "0.015"), "nus": ("0.075", "0.015"), "flickr": ("0.15", "0.015")}


def val(t, k):
    return t[t.index(k) + 1]


for ds, rel in CUR.items():
    base = shlex.split(open(os.path.join(V6, rel)).read())[2:]
    for arm in ("FK", "PFK"):
        tag = TAGS[ds].format(a=arm); full = shlex.split(open(os.path.join(HERE, "cmds", tag + ".cmd")).read()); i = full.index("train_siglip2.py"); pre, t = full[:i], full[i + 1:]
        ok(f"{tag}: route is the pfk /data route", val(pre, "--route") == "/data/yschoi/gdna_fixedh_route/pfk")
        ok(f"{tag}: entry", os.path.basename(pre[1]) == ("pcm_entry.py" if arm == "PFK" else "storage_entry.py") and (arm == "FK" or (val(pre, "--mode") == "p1" and os.path.basename(val(pre, "--relation")).startswith("pcm_rel_"))))
        d = {base[j - 1]: t[j] for j in range(len(base)) if base[j] != t[j]}
        ok(f"{tag}: differs from CURRENT only by tag, epsilons, routing_space", d == {"--tag": tag, "--sinkhorn_epsilon_init": EXP[ds][0], "--sinkhorn_epsilon_final": EXP[ds][1]} and t[len(base):] == ["--routing_space", "clip_dense"], str(d))
        ok(f"{tag}: unsupervised, no gumbel, 5 slots, seed 42", val(t, "--hash_target_mode") == "siglip_cos" and "--no_gumbel_softmax" in t and val(t, "--num_semantic_parts") == "5" and val(t, "--random_seed") == "42")
for arm, stem in (("FK", "FKSMK"), ("PFK", "PFKSMK")):
    t = shlex.split(open(os.path.join(HERE, "cmds", f"td1_flickr_V6fK64apG0PS{stem}_s42.cmd")).read())
    ok(f"{stem}: two epochs with eval on both", val(t, "--stop_after_epoch") == "1" and val(t, "--eval_every") == "1" and val(t, "--routing_space") == "clip_dense" and val(t, "--sinkhorn_epsilon_init") == "0.15")
runner = open(os.path.join(HERE, "run_pfk.sh")).read()
ok("runner reads no official or terminal path", not any(x in runner for x in ("stageT", "APPROVAL_FILE", "official", "test_coco")))
ok("runner keeps hash 0 on the decoder", "env PYTHONHASHSEED=0" in runner and "[hash] PYTHONHASHSEED=0" in runner)

# 2. frozen-key args check against the three real CURRENT args
for g, ds in (("coco_T10W15", "coco"), ("nus_base", "nus"), ("flickr25k_base", "flickr")):
    p = S.args_of(S.parent_dir(g)); only = S.ONLY_NEW[g]; a = dict(p); a.update(only)
    a.update(routing_space="clip_dense", sinkhorn_epsilon_init=EXP[ds][0], sinkhorn_epsilon_final=EXP[ds][1], tag="x", date="x", save_result_path="x", save_log_path="x", save_model_state_path="x")
    ok(f"{g}: the pre-registered change is accepted", not S.args_bad(a, p, S.PATHS, only), str(S.args_bad(a, p, S.PATHS, only)))
    for k, v in (("routing_space", "adapted"), ("sinkhorn_epsilon_init", "1.0"), ("sinkhorn_epsilon_final", "0.1"), ("sinkhorn_lambda_a", "0.02"), ("lambda_wasserstein", "0.05"), ("patch_value_source", "dense"), ("hash_target_mode", "jaccard"), ("random_seed", "43")):
        b = dict(a); b[k] = v; ok(f"{g}: refuses {k}={v}", bool(S.args_bad(b, p, S.PATHS, only)))
    b = dict(a); b.pop("routing_space"); ok(f"{g}: refuses a missing routing_space", bool(S.args_bad(b, p, S.PATHS, only)))

# 3. replay
tmp = tempfile.mkdtemp(); stored = json.load(open(os.path.join(PCM, "summary_pcm.json"))); PT = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42", "nus_base": "td1_nus_V6fK64apG0PS{a}_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PS{a}_N9_s42"}
MAP = {"FK": "PCM0", "PFK": "PCM1"}
for a, b in MAP.items():
    shutil.copytree(os.path.join(PCM, "out", b), os.path.join(tmp, a), ignore=shutil.ignore_patterns("*.pth")); M.TAG[a] = {g: PT[g].format(a=b) for g in M.GROUPS}
M.OUT = tmp; S.OUT = tmp; M.HERE = tmp; S.cell_rc0 = lambda t: True; S.run_dir = lambda t: None
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        M.main()
except SystemExit as e:
    ok("complete on real outputs (exit 0)", e.code == 0, str(e.code))
out = json.load(open(os.path.join(tmp, "summary_pfk.json")))
for g in M.GROUPS:
    for a, b in MAP.items():
        ok(f"{g} {a}: screen equals the stored {b} verdict", out[g][a]["criteria"] == stored[g][b]["criteria"] and out[g][a]["advance"] == stored[g][b]["advance"] and out[g][a]["gate"] == stored[g][b]["gate"])
txt = open(os.path.join(tmp, "SUMMARY_PFK.md")).read()
ok("PFK − PCM1 is zero when PFK is the PCM1 output", txt.count("mAP +0.0000; U/N +0.0000; pair +0.0%; S4 +0.0000") == 3)
ok("a failing screen is printed as FAIL", "-> FAIL." in txt)
lp = os.path.join(tmp, "PFK", "decoding", "nus_base_s42.log"); t = open(lp).read(); open(lp, "w").write(t.split("\n", 1)[1]); S.ARM = "PFK"; S.TAG = M.TAG["PFK"]
ok("fault INCOMPLETE: decoder without the hash-0 line", bool(S.cell("nus_base")["missing"]))
jp = os.path.join(tmp, "FK", "mideval", "coco_T10W15_s42.json"); os.remove(jp); S.ARM = "FK"; S.TAG = M.TAG["FK"]
ok("fault INCOMPLETE: missing mideval output", bool(S.cell("coco_T10W15")["missing"]))
shutil.rmtree(tmp)
print("\n" + ("ALL EXPECTATIONS HELD" if not fails else "FAILED: " + str(fails))); sys.exit(1 if fails else 0)
