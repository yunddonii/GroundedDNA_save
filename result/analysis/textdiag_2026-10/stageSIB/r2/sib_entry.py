"""SIB entry, revision r2 (2026-11-03; r2 = corrected negative-relation contract, decision_ia_completed_sib_review_20261103; directive_sib_pev_20261103.txt section 1).
  sib_entry.py --sib off|b0|b01 --graph GRAPH.npz|none -- train_siglip2.py <args...>
Loads the SIB trainer overlay (stageSIB/overlay/train_siglip2.py, built by build_overlay.py from the pinned file; digest asserted) as the
module train_siglip2 and executes its unchanged __main__ block. b0 = SIB0 (beta 0), b01 = SIB (beta .1); off = every hunk on the pinned path
(default-off parity). Installs stageCK/compact_save (final / best checkpoints written slim). The SIB model is the CURRENT architecture, so
scorers load SIB runs through the default (pinned) path; this entry is only for training. At exit writes <run dir>/sib_stats.json (per-epoch
loss parts, R, anchors / edges per axis, q entropy, usage entropy, hard codon sharing on edges, sampler coverage) and sib_entry.json."""
import hashlib, json, os, sys

WT = "/home/yschoi/gdna_textdiag"; HERE = os.path.dirname(os.path.abspath(__file__))   # stageSIB/r2 (revision r2)
OVL = os.path.join(os.path.dirname(HERE), "overlay")          # the unchanged r1 trainer overlay (digest asserted); it imports sib_core = r2's
CK = os.path.join(os.path.dirname(os.path.dirname(HERE)), "stageCK")
OVL_SHA = "755a15e16e6053155a02c664729b4d9c22fb7e86c182b94e2cdef10b03626775"
for p in (os.path.join(WT, "scripts"), WT, CK, HERE, OVL):
    sys.path.insert(0, p)                                     # final order: OVL, HERE, CK, WT, WT/scripts
import compact_save                                           # noqa: E402
import sib_core                                               # noqa: E402
assert sib_core.__file__ == os.path.join(HERE, "sib_core.py"), sib_core.__file__   # r2 relation contract
dg = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()

argv = sys.argv[1:]
assert argv[:1] == ["--sib"] and argv[1] in ("off", "b0", "b01") and argv[2:3] == ["--graph"] and argv[4:5] == ["--"], \
    "usage: sib_entry.py --sib off|b0|b01 --graph GRAPH.npz|none -- train_siglip2.py <args>"
mode, gpath = argv[1], argv[3]
assert os.path.basename(argv[5]) == "train_siglip2.py", "the SIB entry is for training only"
assert dg(os.path.join(OVL, "train_siglip2.py")) == OVL_SHA, "overlay changed: rebuild with build_overlay.py and re-pin"
if mode != "off":
    sib_core.STATE.update(on=True, beta={"b0": 0.0, "b01": 0.1}[mode], graph=sib_core.load_graph(gpath), graph_path=gpath)
compact_save.install()
os.chdir(WT)
import train_siglip2 as T                                     # noqa: E402  the overlay
assert T.__file__ == os.path.join(OVL, "train_siglip2.py"), T.__file__
OVL_FILE = T.__file__
T.__dict__["__file__"] = os.path.join(WT, "train_siglip2.py")   # the trainer derives result/ from __file__: keep runs in the worktree result/
print(f"[sib] mode={mode} beta={sib_core.STATE['beta']} graph={gpath} ({dg(gpath)[:16] if mode != 'off' else '-'}); overlay sha256={OVL_SHA}; "
      f"sib_core.py sha256={dg(sib_core.__file__)}; compact_save.py sha256={dg(compact_save.__file__)}", flush=True)
sys.argv = argv[5:]
src = open(OVL_FILE).read(); key = "if __name__ == '__main__':"
assert src.count(key) == 1
try:
    exec(compile("if True:" + src.split(key, 1)[1], OVL_FILE, "exec"), T.__dict__)
except SystemExit as e:
    if e.code not in (None, 0):
        raise
run_dir = getattr(T.__dict__.get("args"), "save_model_state_path", None)
if sib_core.STATE["on"]:
    sib_core.dump_stats(run_dir)
info = {"mode": mode, "beta": sib_core.STATE["beta"], "graph": gpath, "overlay_sha256": OVL_SHA, "sib_core_sha256": dg(sib_core.__file__),
        "compact_slimmed": compact_save.STATE["slimmed"], "steps": {str(k): v["steps"] for k, v in sib_core.STATE["stats"].items()}}
if run_dir and os.path.isdir(run_dir):
    json.dump(info, open(os.path.join(run_dir, "sib_entry.json"), "w"), indent=1)
print(f"[sib] done mode={mode}; slimmed {len(compact_save.STATE['slimmed'])} checkpoint file(s); SIB steps {info['steps']}", flush=True)
if sib_core.STATE["on"] and not sib_core.STATE["stats"]:
    sys.exit(1)
