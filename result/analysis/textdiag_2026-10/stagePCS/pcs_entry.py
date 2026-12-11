"""PCS entry (2026-11-05): stagePCM/pcm_entry.py, mode p1 only, with the two multipliers from gamma.json for the dataset in the command.
  pcs_entry.py --mode p1 --relation REL.npz --route /data/... -- train_siglip2.py <args...>
Loads the digest-pinned overlays (stagePCM/overlay) as train_siglip2 and loss_siglip2 and executes the trainer's unchanged __main__ block. The trainer's __file__ names a path under --route, so the run dir goes to /data.
PCM keeps the CURRENT model state_dict, so scorers load runs through the default path. This entry is for training only. Writes pcm_stats.json, pcm_entry.json and, in p1, pcm_heads.pth into the run dir."""
import hashlib, json, os, sys

WT = "/home/yschoi/gdna_textdiag"; HERE = os.path.dirname(os.path.abspath(__file__)); OVL = os.path.join(HERE, "overlay"); CK = os.path.join(os.path.dirname(HERE), "stageCK")
OVL_SHA = {"train_siglip2.py": "d9de01d807734b781494b251e47b61639520101f515d596beebfc0a93fd996e4", "loss_siglip2.py": "8548133142ec241a6c9c5423515ea35814518046656d2aee613effb379859fcf"}
for p in (os.path.join(WT, "scripts"), WT, CK, HERE, OVL):
    sys.path.insert(0, p)                                     # final order: OVL, HERE, CK, WT, WT/scripts
dg = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
argv = sys.argv[1:]
assert argv[:1] == ["--mode"] and argv[1] == "p1" and argv[2:3] == ["--relation"] and argv[4:5] == ["--route"] and argv[6:7] == ["--"] and os.path.basename(argv[7]) == "train_siglip2.py", "usage: see docstring"
mode, rpath, route = argv[1], argv[3], argv[5]
assert os.path.isabs(route) and route.startswith("/data/"), route
assert "--no-post_eval_compositional" in argv, "the other __file__ uses must stay off"
for n, s in OVL_SHA.items():
    assert dg(os.path.join(OVL, n)) == s, f"overlay {n} changed: rebuild and re-pin"
os.makedirs(os.path.join(route, "result"), exist_ok=True)
import compact_save                                           # noqa: E402
import pcm_core                                               # noqa: E402
import loss_siglip2                                           # noqa: E402
assert pcm_core.__file__ == os.path.join(HERE, "pcm_core.py") and loss_siglip2.__file__ == os.path.join(OVL, "loss_siglip2.py"), (pcm_core.__file__, loss_siglip2.__file__)
rel = pcm_core.load_relation(rpath); assert dg(rpath) == rel["meta"]["npz_sha256"], "relation npz differs from its meta"
pcm_core.STATE.update(mode=mode, rel=rel, rel_path=os.path.realpath(rpath))
GT = json.load(open(os.path.join(HERE, "gamma.json")))["table"][argv[argv.index("--dataset") + 1]]; pcm_core.STATE["gamma"].update(local=GT["gamma_local"], text=GT["gamma_text"])
compact_save.install(); os.chdir(WT)
import train_siglip2 as T                                     # noqa: E402  the overlay
assert T.__file__ == os.path.join(OVL, "train_siglip2.py"), T.__file__
OVL_FILE = T.__file__
T.__dict__["__file__"] = os.path.join(route, "train_siglip2.py")   # result_root = dirname(realpath(__file__)) + /result
print(f"[pcm] gamma local={GT['gamma_local']} text={GT['gamma_text']}; mode={mode} relation={rpath} ({dg(rpath)[:16]}); route={route}; overlays {OVL_SHA}; pcm_core.py sha256={dg(pcm_core.__file__)}", flush=True)
sys.argv = argv[7:]
src = open(OVL_FILE).read(); key = "if __name__ == '__main__':"
assert src.count(key) == 1
try:
    exec(compile("if True:" + src.split(key, 1)[1], OVL_FILE, "exec"), T.__dict__)
except SystemExit as e:
    if e.code not in (None, 0):
        raise
run_dir = getattr(T.__dict__.get("args"), "save_model_state_path", None)
pcm_core.dump(run_dir)
info = {"mode": mode, "gamma": pcm_core.STATE["gamma"], "relation": rpath, "relation_sha256": dg(rpath), "overlay_sha256": OVL_SHA, "pcm_core_sha256": dg(pcm_core.__file__), "bound": pcm_core.STATE["bound"], "a": pcm_core.STATE["a"], "compact_slimmed": compact_save.STATE["slimmed"]}
if run_dir and os.path.isdir(run_dir):
    json.dump(info, open(os.path.join(run_dir, "pcm_entry.json"), "w"), indent=1)
print(f"[pcm] done mode={mode}; bound={pcm_core.STATE['bound']}; epochs with stats {len(pcm_core.STATE['stats'])}", flush=True)
if not pcm_core.STATE["bound"] or not pcm_core.STATE["stats"]:
    sys.exit(1)
