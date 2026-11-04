"""FNE-LEO entry (2026-11-03; decision_fne_leo_screen_20261103).
  fne_entry.py --fne off|on --relation REL.npz|none -- train_siglip2.py <args...>
Loads the FNE trainer overlay (stageFNE/overlay/train_siglip2.py, built by build_overlay.py from the pinned file; digest asserted) as the
module train_siglip2 and executes its unchanged __main__ block. off = every hunk on the pinned path (flag-off parity); on = the lexical-overlap
exclusion of fne_core. Installs stageCK/compact_save (final / best checkpoints written slim). FNE keeps the CURRENT architecture, so scorers
load FNE runs through the default (pinned) path; this entry is only for training. At exit writes <run dir>/fne_stats.json (on) and
fne_entry.json."""
import hashlib, json, os, sys

WT = "/home/yschoi/gdna_textdiag"; HERE = os.path.dirname(os.path.abspath(__file__))
OVL = os.path.join(HERE, "overlay"); CK = os.path.join(os.path.dirname(HERE), "stageCK")
OVL_SHA = "df22d611b3cd6da4d3976d080ac10e403b123e65ed1ab751bf1d2ef0a997a9a4"
for p in (os.path.join(WT, "scripts"), WT, CK, HERE, OVL):
    sys.path.insert(0, p)                                     # final order: OVL, HERE, CK, WT, WT/scripts
import compact_save                                           # noqa: E402
import fne_core                                               # noqa: E402
assert fne_core.__file__ == os.path.join(HERE, "fne_core.py"), fne_core.__file__
dg = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()

argv = sys.argv[1:]
assert argv[:1] == ["--fne"] and argv[1] in ("off", "on") and argv[2:3] == ["--relation"] and argv[4:5] == ["--"], \
    "usage: fne_entry.py --fne off|on --relation REL.npz|none -- train_siglip2.py <args>"
mode, rpath = argv[1], argv[3]
assert os.path.basename(argv[5]) == "train_siglip2.py", "the FNE entry is for training only"
assert dg(os.path.join(OVL, "train_siglip2.py")) == OVL_SHA, "overlay changed: rebuild with build_overlay.py and re-pin"
if mode == "on":
    rel = fne_core.load_relation(rpath)
    assert dg(rpath) == rel["meta"]["npz_sha256"], "relation npz differs from its meta"
    fne_core.STATE.update(on=True, rel=rel, rel_path=os.path.realpath(rpath))
else:
    assert rpath == "none", "--fne off takes --relation none"
compact_save.install()
os.chdir(WT)
import train_siglip2 as T                                     # noqa: E402  the overlay
assert T.__file__ == os.path.join(OVL, "train_siglip2.py"), T.__file__
OVL_FILE = T.__file__
T.__dict__["__file__"] = os.path.join(WT, "train_siglip2.py")   # the trainer derives result/ from __file__: keep runs in the worktree result/
print(f"[fne] mode={mode} relation={rpath} ({dg(rpath)[:16] if mode == 'on' else '-'}); overlay sha256={OVL_SHA}; "
      f"fne_core.py sha256={dg(fne_core.__file__)}; compact_save.py sha256={dg(compact_save.__file__)}", flush=True)
sys.argv = argv[5:]
src = open(OVL_FILE).read(); key = "if __name__ == '__main__':"
assert src.count(key) == 1
try:
    exec(compile("if True:" + src.split(key, 1)[1], OVL_FILE, "exec"), T.__dict__)
except SystemExit as e:
    if e.code not in (None, 0):
        raise
run_dir = getattr(T.__dict__.get("args"), "save_model_state_path", None)
if fne_core.STATE["on"]:
    fne_core.dump_stats(run_dir)
steps = {e: {m: v["calls"] for m, v in ax.items()} for e, ax in fne_core.STATE["stats"].items()}
info = {"mode": mode, "relation": rpath, "relation_sha256": dg(rpath) if mode == "on" else None, "overlay_sha256": OVL_SHA,
        "fne_core_sha256": dg(fne_core.__file__), "bound": fne_core.STATE["bound"], "compact_slimmed": compact_save.STATE["slimmed"], "calls": steps}
if run_dir and os.path.isdir(run_dir):
    json.dump(info, open(os.path.join(run_dir, "fne_entry.json"), "w"), indent=1)
print(f"[fne] done mode={mode}; bound={fne_core.STATE['bound']}; slimmed {len(compact_save.STATE['slimmed'])} checkpoint file(s); calls {steps}", flush=True)
if fne_core.STATE["on"] and (not fne_core.STATE["bound"] or not fne_core.STATE["stats"]):
    sys.exit(1)
