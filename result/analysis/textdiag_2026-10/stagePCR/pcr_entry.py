"""PCR entry (2026-11-05): stagePCT/pct_entry.py with path-only changes. Same pinned objective files, read from stagePCT; gamma files and run dirs in new locations. pcr_entry.py --relation REL.npz --route /data/... -- train_siglip2.py <args...>
Loads the digest-pinned stagePCT overlays and executes the trainer's unchanged __main__ block; the trainer's __file__ names a path under --route. The model state_dict is unchanged, so scorers use the default path. Training only. Refuses --resume-like starts by refusing an existing gamma file."""
import hashlib, json, os, sys

WT = "/home/yschoi/gdna_textdiag"; HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.join(os.path.dirname(HERE), "stagePCT"); OVL = os.path.join(PT, "overlay"); CK = os.path.join(os.path.dirname(HERE), "stageCK")
OVL_SHA = {"train_siglip2.py": "5726e0cea4a29428ba656b3dc0cca4c1001a11e4a814103c3104c20a3011ae6e", "loss_siglip2.py": "4ebe88b9d4ddca69b322c9e8edcfff95f227d6746eef05fe8c0cd7c7b4095601"}
PM = os.path.join(os.path.dirname(HERE), "stagePCM")
for p in (os.path.join(WT, "scripts"), WT, CK, PM, PT, OVL):
    sys.path.insert(0, p)                                     # final order: OVL, PT, PM, CK, WT, WT/scripts
dg = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
argv = sys.argv[1:]
assert argv[:1] == ["--relation"] and argv[2:3] == ["--route"] and argv[4:5] == ["--"] and os.path.basename(argv[5]) == "train_siglip2.py", "usage: see docstring"
mode, rpath, route = "text_only", argv[1], argv[3]
assert os.path.isabs(route) and route.startswith("/data/"), route
assert "--no-post_eval_compositional" in argv, "the other __file__ uses must stay off"
for n, s in OVL_SHA.items():
    assert dg(os.path.join(OVL, n)) == s, f"overlay {n} changed: rebuild and re-pin"
os.makedirs(os.path.join(route, "result"), exist_ok=True)
import compact_save                                           # noqa: E402
import loss_siglip2                                           # noqa: E402
import pcm_core                                               # noqa: E402
import pct_core                                               # noqa: E402
assert pct_core.__file__ == os.path.join(PT, "pct_core.py") and pcm_core.__file__ == os.path.join(PM, "pcm_core.py") and loss_siglip2.__file__ == os.path.join(OVL, "loss_siglip2.py"), (pct_core.__file__, pcm_core.__file__, loss_siglip2.__file__)
rel = pcm_core.load_relation(rpath); assert dg(rpath) == rel["meta"]["npz_sha256"], "relation npz differs from its meta"
pcm_core.STATE.update(mode="p0", rel=rel, rel_path=os.path.realpath(rpath))
TAG = argv[argv.index("--tag") + 1]; GF = os.path.join(HERE, "out", "gamma", TAG + ".json"); os.makedirs(os.path.dirname(GF), exist_ok=True)
assert not os.path.exists(GF), f"gamma file already exists, refusing to recalibrate: {GF}"
pct_core.CAL["path"] = GF
compact_save.install(); os.chdir(WT)
import train_siglip2 as T                                     # noqa: E402  the overlay
assert T.__file__ == os.path.join(OVL, "train_siglip2.py") and T._PCT is pct_core, T.__file__
OVL_FILE = T.__file__
T.__dict__["__file__"] = os.path.join(route, "train_siglip2.py")   # result_root = dirname(realpath(__file__)) + /result
print(f"[pcm] mode={mode} relation={rpath} ({dg(rpath)[:16]}); route={route}; overlays {OVL_SHA}; pct_core.py sha256={dg(pct_core.__file__)}; pcm_core.py sha256={dg(pcm_core.__file__)}", flush=True)
sys.argv = argv[5:]
src = open(OVL_FILE).read(); key = "if __name__ == '__main__':"
assert src.count(key) == 1
try:
    exec(compile("if True:" + src.split(key, 1)[1], OVL_FILE, "exec"), T.__dict__)
except SystemExit as e:
    if e.code not in (None, 0):
        raise
run_dir = getattr(T.__dict__.get("args"), "save_model_state_path", None)
pct_core.dump(run_dir)
info = {"mode": mode, "relation": rpath, "relation_sha256": dg(rpath), "overlay_sha256": OVL_SHA, "pcm_core_sha256": dg(pcm_core.__file__), "bound": pcm_core.STATE["bound"], "a": pcm_core.STATE["a"], "calibration": pct_core.CAL["record"], "pct_core_sha256": dg(pct_core.__file__), "compact_slimmed": compact_save.STATE["slimmed"]}
if run_dir and os.path.isdir(run_dir):
    json.dump(info, open(os.path.join(run_dir, "pcm_entry.json"), "w"), indent=1)
print(f"[pcm] done mode={mode}; bound={pcm_core.STATE['bound']}; epochs with stats {len(pcm_core.STATE['stats'])}", flush=True)
if not pcm_core.STATE["bound"] or not pcm_core.STATE["stats"]:
    sys.exit(1)
