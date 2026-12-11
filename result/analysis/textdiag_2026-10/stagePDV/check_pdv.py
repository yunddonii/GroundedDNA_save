"""PDV offline checks (2026-11-06). No scorer, no trainer, no GPU. Replays summarize_pdv.py on the real PCM outputs (PCM0 stands in for CDV, PCM1 for PDV): the screen must equal the stored PCM verdict, PDV − PCM1 must be zero,
and broken inputs must give INCOMPLETE. The dense args check must accept the pre-registered change and refuse each single deviation. Every generated command is re-read and compared with its parent."""
import contextlib, importlib.util, io, json, os, shlex, shutil, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); PCM = os.path.join(TD, "stagePCM"); V6 = os.path.join(TD, "stageV6")
s = importlib.util.spec_from_file_location("summarize_pdv", os.path.join(HERE, "summarize_pdv.py")); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
S = M.S; fails = []


def ok(n, c, note=""):
    print(f"{'ok  ' if c else 'FAIL'} {n} {note}"); (c) or fails.append(n)


# 1. commands
CUR = {"coco": "cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s42.cmd", "nus": "cmds_v6f/td1_nus_V6fK64apG0PS_N9_s42.cmd", "flickr": "cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd"}
TAGS = {"coco": "td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42", "nus": "td1_nus_V6fK64apG0PS{a}_N9_s42", "flickr": "td1_flickr_V6fK64apG0PS{a}_N9_s42"}


def val(t, k):
    return t[t.index(k) + 1]


for ds, rel in CUR.items():
    base = shlex.split(open(os.path.join(V6, rel)).read())[2:]
    for arm in ("CDV", "PDV"):
        tag = TAGS[ds].format(a=arm); full = shlex.split(open(os.path.join(HERE, "cmds", tag + ".cmd")).read()); i = full.index("train_siglip2.py"); pre, t = full[:i], full[i + 1:]
        ok(f"{tag}: route is the pdv /data route", val(pre, "--route") == "/data/yschoi/gdna_fixedh_route/pdv")
        ok(f"{tag}: entry", os.path.basename(pre[1]) == ("pcm_entry.py" if arm == "PDV" else "storage_entry.py") and (arm == "CDV" or (val(pre, "--mode") == "p1" and os.path.basename(val(pre, "--relation")).startswith("pcm_rel_"))))
        d = {base[j - 1]: t[j] for j in range(len(base)) if base[j] != t[j]}
        ok(f"{tag}: differs from CURRENT only by tag, key source, value source", d == {"--tag": tag, "--routing_key_source": "packed_dense"} and t[len(base):] == ["--patch_value_source", "dense"], str(d))
        ok(f"{tag}: no frozen routing, epsilons as CURRENT", "--routing_space" not in t and val(t, "--sinkhorn_epsilon_init") == val(base, "--sinkhorn_epsilon_init") and val(t, "--sinkhorn_epsilon_final") == val(base, "--sinkhorn_epsilon_final"))
        ok(f"{tag}: unsupervised, no gumbel, 5 slots, seed 42", val(t, "--hash_target_mode") == "siglip_cos" and "--no_gumbel_softmax" in t and val(t, "--num_semantic_parts") == "5" and val(t, "--random_seed") == "42")
for arm, stem in (("CDV", "CDVSMK"), ("PDV", "PDVSMK")):
    t = shlex.split(open(os.path.join(HERE, "cmds", f"td1_flickr_V6fK64apG0PS{stem}_s42.cmd")).read())
    ok(f"{stem}: two epochs with eval on both", val(t, "--stop_after_epoch") == "1" and val(t, "--eval_every") == "1" and val(t, "--routing_key_source") == "packed_dense" and val(t, "--patch_value_source") == "dense" and "--routing_space" not in t)
runner = open(os.path.join(HERE, "run_pdv.sh")).read()
ok("runner reads no official or terminal path", not any(x in runner for x in ("stageT", "APPROVAL_FILE", "official", "test_coco")))
ok("runner keeps hash 0 on the decoder", "env PYTHONHASHSEED=0" in runner and "[hash] PYTHONHASHSEED=0" in runner)

# 2. dense args check against the three real CURRENT args
for g in ("coco_T10W15", "nus_base", "flickr25k_base"):
    p = S.args_of(S.parent_dir(g)); only = S.ONLY_NEW[g]; a = dict(p); a.update(only)
    a.update(routing_key_source="packed_dense", patch_value_source="dense", tag="x", date="x", save_result_path="x", save_log_path="x", save_model_state_path="x")
    ok(f"{g}: the pre-registered change is accepted", not S.args_bad(a, p, S.PATHS, only), str(S.args_bad(a, p, S.PATHS, only)))
    ok(f"{g}: parent keys were residual", p.get("routing_key_source") == "packed_residual" and p.get("patch_value_source", only.get("patch_value_source")) == "residual")
    for k, v in (("routing_key_source", "packed_residual"), ("patch_value_source", "residual"), ("routing_space", "clip_dense"), ("sinkhorn_epsilon_init", "0.15"), ("sinkhorn_epsilon_final", "0.015"), ("sinkhorn_lambda_a", "0.02"), ("lambda_wasserstein", "0.01"), ("hash_target_mode", "jaccard"), ("random_seed", "43")):
        b = dict(a); b[k] = v; ok(f"{g}: refuses {k}={v}", bool(S.args_bad(b, p, S.PATHS, only)))
    b = dict(a); b.pop("patch_value_source"); ok(f"{g}: refuses a missing patch_value_source", bool(S.args_bad(b, p, S.PATHS, only)))

# 3. replay
tmp = tempfile.mkdtemp(); stored = json.load(open(os.path.join(PCM, "summary_pcm.json"))); PT = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42", "nus_base": "td1_nus_V6fK64apG0PS{a}_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PS{a}_N9_s42"}
MAP = {"CDV": "PCM0", "PDV": "PCM1"}
for a, b in MAP.items():
    shutil.copytree(os.path.join(PCM, "out", b), os.path.join(tmp, a), ignore=shutil.ignore_patterns("*.pth")); M.TAG[a] = {g: PT[g].format(a=b) for g in M.GROUPS}
M.OUT = tmp; S.OUT = tmp; M.HERE = tmp; S.cell_rc0 = lambda t: True; S.run_dir = lambda t: None
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        M.main()
except SystemExit as e:
    ok("complete on real outputs (exit 0)", e.code == 0, str(e.code))
out = json.load(open(os.path.join(tmp, "summary_pdv.json")))
for g in M.GROUPS:
    for a, b in MAP.items():
        ok(f"{g} {a}: screen equals the stored {b} verdict", out[g][a]["criteria"] == stored[g][b]["criteria"] and out[g][a]["advance"] == stored[g][b]["advance"] and out[g][a]["gate"] == stored[g][b]["gate"])
txt = open(os.path.join(tmp, "SUMMARY_PDV.md")).read()
ok("PDV − PCM1 is zero when PDV is the PCM1 output", txt.count("mAP +0.0000; U/N +0.0000; pair +0.0%; S4 +0.0000") == 3)
ok("PDV − PFK is printed on every dataset", txt.count("**PDV − PFK") == 3)
ok("a failing screen is printed as FAIL", "-> FAIL." in txt)
lp = os.path.join(tmp, "PDV", "decoding", "nus_base_s42.log"); t = open(lp).read(); open(lp, "w").write(t.split("\n", 1)[1]); S.ARM = "PDV"; S.TAG = M.TAG["PDV"]
ok("fault INCOMPLETE: decoder without the hash-0 line", bool(S.cell("nus_base")["missing"]))
jp = os.path.join(tmp, "CDV", "mideval", "coco_T10W15_s42.json"); os.remove(jp); S.ARM = "CDV"; S.TAG = M.TAG["CDV"]
ok("fault INCOMPLETE: missing mideval output", bool(S.cell("coco_T10W15")["missing"]))
shutil.rmtree(tmp)
print("\n" + ("ALL EXPECTATIONS HELD" if not fails else "FAILED: " + str(fails))); sys.exit(1 if fails else 0)
