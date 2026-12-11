"""PEV entry wrapper (2026-11-03; directive_sib_pev_20261103.txt section 2). Pinned sources are not edited.
  pev_entry.py --pev off|mean|lse -- <script.py> <args...>
Always: loads the PEV overlay of model_siglip2.py (the pinned file + 2 documented hunks: an import and the explicit image-call context
around the one image quantizer call; verified byte for byte against make_overlay.expected_overlay()) as the process's model_siglip2
module, and installs stageCK/compact_save (final / best checkpoints saved slim). --pev mean|lse additionally installs pev_quant (patch-
evidence quantizer path for the image call, output extras, loss wiring) with the archived per-dataset tau_p / tau_c (calib/). --pev off
installs nothing else: the image-call context is a no-op for the original quantizer (default-off parity path). train_siglip2.py runs as an
imported module whose own __main__ block is executed unchanged; any other script runs through runpy. Prints digests and counters at exit;
with --pev mean|lse a script during which the PEV image path never ran exits 1. The PEV mode is NOT recorded in args.txt / the checkpoint:
every later load of a PEV run must go through this entry with the same mode (tags contain PEVM / PEVL)."""
import hashlib, json, os, runpy, sys

WT = "/home/yschoi/gdna_textdiag"
HERE = os.path.dirname(os.path.abspath(__file__)); OVL = os.path.join(HERE, "overlay"); TD = os.path.dirname(HERE)
for p in (os.path.join(WT, "scripts"), WT, os.path.join(TD, "stageCK"), HERE, OVL):
    sys.path.insert(0, p)                                     # final order: OVL, HERE, stageCK, WT, WT/scripts
import make_overlay                                           # noqa: E402
dg = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
assert open(os.path.join(OVL, "model_siglip2.py")).read() == make_overlay.expected_overlay(), "overlay != pinned base + documented hunks"
import model_siglip2 as MS                                    # noqa: E402  the overlay
assert MS.__file__ == os.path.join(OVL, "model_siglip2.py"), MS.__file__
import loss_siglip2 as LS                                     # noqa: E402
assert LS.__file__ == os.path.join(WT, "loss_siglip2.py"), LS.__file__
import compact_save                                           # noqa: E402
import pev_quant as PQ                                        # noqa: E402

argv = sys.argv[1:]
assert argv[:1] == ["--pev"] and argv[1] in ("off", "mean", "lse") and argv[2:3] == ["--"], "usage: pev_entry.py --pev off|mean|lse -- <script> <args>"
MODE = argv[1]; script = argv[3]
compact_save.install()
PQ.install(MS, LS, MODE)
print(f"[pev] mode={MODE}; pev_entry.py sha256={dg(__file__)}; pev_quant.py sha256={dg(PQ.__file__)}; pev_ctx.py sha256={dg(os.path.join(HERE, 'pev_ctx.py'))}; "
      f"overlay sha256={dg(MS.__file__)}; base model_siglip2.py sha256={dg(make_overlay.BASE)}; loss_siglip2.py sha256={dg(LS.__file__)}; "
      f"compact_save.py sha256={dg(compact_save.__file__)}", flush=True)
sys.argv = argv[3:]
try:
    if os.path.basename(script) == "train_siglip2.py":
        os.chdir(WT)
        import train_siglip2 as T                                                 # noqa: E402
        assert T.__file__ == os.path.join(WT, "train_siglip2.py"), T.__file__
        src = open(T.__file__).read(); key = "if __name__ == '__main__':"
        assert src.count(key) == 1
        exec(compile("if True:" + src.split(key, 1)[1], T.__file__, "exec"), T.__dict__)
    else:
        runpy.run_path(script, run_name="__main__")
except SystemExit as e:
    if e.code not in (None, 0):
        raise
assert sys.modules["model_siglip2"] is MS, "a different model_siglip2 module was used"
st = PQ.summary() | {"compact_saved": compact_save.STATE["slimmed"]}
print(f"[pev] mode={MODE}; image calls {st['image_calls']}; ema writes {st['ema_writes']}; stats {json.dumps(st, default=float)}", flush=True)
if MODE != "off" and st["image_calls"] == 0:
    sys.exit(1)
