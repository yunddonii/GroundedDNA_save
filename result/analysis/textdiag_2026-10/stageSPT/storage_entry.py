"""SPT entry (2026-11-08; PREREGISTRATION.md here). stageV6/fixed_sgp_lr05/storage_entry.py, with the digest-pinned overlay as the loss module and spt_entry.json in the run dir. It keeps the name storage_entry.py because the unchanged input probe accepts only that name.
Same worktree trainer file, same compact_save, same argv, same working directory, same run-directory route. A loss module imported from anywhere else is refused before any directory is made.
  storage_entry.py --route /data/... -- train_siglip2.py <args...>"""
import hashlib, json, os, sys, types
WT = "/home/yschoi/gdna_textdiag"; HERE = os.path.dirname(os.path.abspath(__file__)); OVL = os.path.join(HERE, "overlay"); CK = os.path.join(WT, "result/analysis/textdiag_2026-10/stageCK")
OVL_SHA = "0ea98af779977fad4879f2c1a5bbc6b45efaad7266d94b9ffcbbc79c1239ceb1"
for p in (os.path.join(WT, "scripts"), WT, CK, OVL):
    sys.path.insert(0, p)                                     # final order: OVL, CK, WT, WT/scripts
argv = sys.argv[1:]
assert argv[:1] == ["--route"] and argv[2:3] == ["--"] and os.path.basename(argv[3]) == "train_siglip2.py", "usage: storage_entry.py --route DIR -- train_siglip2.py <args>"
route = argv[1]; assert os.path.isabs(route) and route.startswith("/data/"), route
assert "--no-post_eval_compositional" in argv, "the other __file__ uses must stay off"
dg = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
OVF = os.path.join(OVL, "loss_siglip2.py")
assert dg(OVF) == OVL_SHA, "overlay changed: rebuild and re-pin"
import loss_siglip2                                           # noqa: E402
assert os.path.realpath(loss_siglip2.__file__) == os.path.realpath(OVF), ("the loss module is not the overlay", loss_siglip2.__file__)
import compact_save                                           # noqa: E402
os.makedirs(os.path.join(route, "result"), exist_ok=True)
compact_save.install(); os.chdir(WT); sys.argv = argv[3:]
TR = os.path.join(WT, "train_siglip2.py")
m = types.ModuleType("__main__"); m.__dict__.update(__file__=os.path.join(route, "train_siglip2.py"), __cached__=None, __loader__=None, __package__="", __spec__=None)
sys.modules["__main__"] = m
print(f"[spt_entry] route={route}; overlay {OVL_SHA}; result_root={os.path.join(os.path.dirname(os.path.realpath(m.__file__)), 'result')}", flush=True)
try:
    exec(compile(open(TR).read(), TR, "exec"), m.__dict__)
except SystemExit as e:
    if e.code not in (None, 0):
        raise
run_dir = getattr(m.__dict__.get("args"), "save_model_state_path", None)
c = dict(loss_siglip2.SPT_COUNTS)
assert run_dir and os.path.isdir(run_dir), ("no run dir", run_dir)
json.dump({"overlay_sha256": OVL_SHA, "loss_file": os.path.realpath(loss_siglip2.__file__), "counts": c, "compact_slimmed": compact_save.STATE["slimmed"]}, open(os.path.join(run_dir, "spt_entry.json"), "w"), indent=1)
print(f"[spt_entry] done; local soft-target terms by form: {c}", flush=True)
if c["dyn"] == 0 or c["static"] != 0:
    sys.exit(1)
