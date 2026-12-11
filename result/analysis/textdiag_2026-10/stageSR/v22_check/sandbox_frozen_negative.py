"""Negative control inside run_sandboxed.sh: the FROZEN sr_axes.build_axes (official-overlap assertion) must fail on the blocked files.
Gated: refuses to run unless every official split file is unreadable (so it never reads a real one)."""
import json
import os
import sys

OFFICIAL = [f"/home/yschoi/GroundedDNA/dataset/{d}/setting1/{f}" for d in ("MSCOCO", "NUSWIDE", "Flickr25k")
            for f in ("test.txt", "database.txt")]
if not all(os.path.isfile(p) and not os.access(p, os.R_OK) and os.stat(p).st_size == 0 for p in OFFICIAL):
    print("not sandboxed: refusing")
    sys.exit(5)
sys.path.insert(0, os.environ.get("SRV22_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import sr_axes as AX  # noqa: E402

rep = {}
for ds in ("flickr", "nus", "coco"):
    try:
        AX.build_axes(ds, with_captions=False)
        rep[ds] = "BUILT"
    except PermissionError as e:
        rep[ds] = f"PermissionError errno {e.errno} {e.filename}"
ok = all(v.startswith("PermissionError") for v in rep.values())
print(json.dumps({"frozen_build_axes": rep, "pass": ok}, indent=1))
sys.exit(0 if ok else 1)
