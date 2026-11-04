"""RG8 entry wrapper (2026-11-02). Installs the region router (region_router.install) in this process, then runs a script as __main__:
  rg8_entry.py --routing_regions K -- <script.py> <args...>      (K = 0: the router is left untouched = the default path)
Used for training (script = train_siglip2.py, the parent's exact arguments with a new --tag) and for every scorer of an RG8 run, so the deployed
plan is the one the model was trained with. Prints the region-router digest and the number of region-router calls; exits 3 if K > 0 and the
region router was never called."""
import hashlib, os, runpy, sys

WT = "/home/yschoi/gdna_textdiag"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts")); sys.path.insert(1, HERE)
import region_router as RR                                   # noqa: E402
assert RR.SRM.__file__.startswith(WT + "/"), RR.SRM.__file__

argv = sys.argv[1:]
assert argv[:1] == ["--routing_regions"] and argv[2:3] == ["--"], "usage: rg8_entry.py --routing_regions K -- <script> <args>"
K = RR.install(int(argv[1]))
dig = hashlib.sha256(open(RR.__file__, "rb").read()).hexdigest()
print(f"[rg8] routing_regions={K} installed; region_router.py sha256={dig}; forward={RR.SRM.SemanticSinkhornRouter.forward.__name__}", flush=True)
sys.argv = argv[3:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as e:
    if e.code not in (None, 0):
        raise
print(f"[rg8] routing_regions={K}; region-router calls {RR.STATE['calls']}", flush=True)
if K > 0 and RR.STATE["calls"] == 0:
    print("[rg8] the region router was never called", flush=True); sys.exit(3)
