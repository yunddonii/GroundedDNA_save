"""RGS8 entry wrapper (2026-11-03; decision_rg8_completed_rgs8_20261103.txt).
  rgs8_entry.py --student_regions K -- <script.py> <args...>
Loads the RGS8 overlay of model_siglip2.py (the pinned file + an explicit router role at its three SemanticSinkhornRouter call sites) as the
process's model_siglip2 module, and installs a role dispatch on SemanticSinkhornRouter.forward:
  role "student" (image-only student distillation) and "image_only" (caption-free forwards = deployment / evaluation) -> the RG8 region forward
  (stageRG8/region_router.py, K regions) when K > 0; role "teacher" (caption-routed) and "ground" -> the original patch forward;
  no role -> RuntimeError (no guessing, no silent fallback). K = 0 sends every role to the patch forward (default-off parity path).
Prints the overlay / region-router digests and the per-role call counts at exit."""
import hashlib, os, runpy, sys

WT = "/home/yschoi/gdna_textdiag"
HERE = os.path.dirname(os.path.abspath(__file__)); OVL = os.path.join(HERE, "overlay")
RG8 = os.path.join(os.path.dirname(HERE), "stageRG8")
for p in (os.path.join(WT, "scripts"), WT, RG8, HERE, OVL):
    sys.path.insert(0, p)                                     # final order: OVL, HERE, RG8, WT, WT/scripts
import rgs8_role                                             # noqa: E402
import region_router as RR                                   # noqa: E402
import model_siglip2 as MS                                   # noqa: E402  the overlay
assert MS.__file__ == os.path.join(OVL, "model_siglip2.py"), MS.__file__
assert RR.SRM.__file__ == os.path.join(WT, "models", "semantic_router.py"), RR.SRM.__file__

argv = sys.argv[1:]
assert argv[:1] == ["--student_regions"] and argv[2:3] == ["--"], "usage: rgs8_entry.py --student_regions K -- <script> <args>"
K = int(argv[1]); RR.STATE["K"] = K
COUNT = {}
REGION_ROLES = ("student", "image_only"); PATCH_ROLES = ("teacher", "ground")


def rgs8_forward(self, *a, **kw):
    r = rgs8_role.ROLE.get()
    if r not in REGION_ROLES + PATCH_ROLES:
        raise RuntimeError(f"[RGS8] SemanticSinkhornRouter called without an explicit role (role={r!r})")
    COUNT[r] = COUNT.get(r, 0) + 1
    if K > 0 and r in REGION_ROLES:
        return RR.region_forward(self, *a, **kw)
    return RR.ORIG_FORWARD(self, *a, **kw)


RR.SRM.SemanticSinkhornRouter.forward = rgs8_forward
dg = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
print(f"[rgs8] student_regions={K}; overlay model_siglip2.py sha256={dg(MS.__file__)}; region_router.py sha256={dg(RR.__file__)}; "
      f"rgs8_role.py sha256={dg(rgs8_role.__file__)}", flush=True)
sys.argv = argv[3:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as e:
    if e.code not in (None, 0):
        raise
assert sys.modules["model_siglip2"] is MS, "a different model_siglip2 module was used"
print(f"[rgs8] student_regions={K}; router calls by role {dict(sorted(COUNT.items()))}; region-router calls {RR.STATE['calls']}", flush=True)
