"""Stage BB (2026-11-25): which smoke_ok.json the cells may use (run_bb.sh cells). Prints its path, or exits 1 with the reason.
  1. the original smoke's out/<ARM>_smoke/smoke_ok.json when it exists (the normal path);
  2. otherwise the near-recovery result out_rescore_near_20261125/<ARM>_smoke/smoke_ok.json, ONLY when that folder's RECOVERY_MANIFEST.json
     names this arm and this original smoke folder, records near rc 0 and check-smoke rc 0, and the smoke_ok.json itself is non-empty with
     integer guards for the three datasets. The original folder is never written (no back-filled smoke_ok there).
Usage: resolve_smoke_ok.py ARM   (BB_OUT_DIR / BB_RECOVERY_DIR override the two roots, for tests)"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
GROUPS = ("coco_T10W15", "nus_base", "flickr25k_base")


def guards_ok(p):
    try:
        g = json.load(open(p))["guards_s"]
        return all(isinstance(g.get(k), int) and g[k] > 0 for k in GROUPS)
    except Exception:
        return False


def resolve(arm, out_dir, rec_dir):
    so = os.path.join(out_dir, f"{arm}_smoke")
    p = os.path.join(so, "smoke_ok.json")
    if os.path.exists(p):
        return (p, None) if os.path.getsize(p) > 0 and guards_ok(p) else (None, f"{p} is empty or has no integer guards")
    rd = os.path.join(rec_dir, f"{arm}_smoke"); man = os.path.join(rd, "RECOVERY_MANIFEST.json"); q = os.path.join(rd, "smoke_ok.json")
    if not os.path.isfile(man):
        return None, f"no {p} and no recovery manifest {man}"
    m = json.load(open(man))
    if m.get("arm") != arm:
        return None, f"recovery manifest arm {m.get('arm')!r} != {arm}"
    if os.path.realpath(str(m.get("original_smoke_dir", ""))) != os.path.realpath(so):
        return None, f"recovery manifest names {m.get('original_smoke_dir')!r}, not {so}"
    if m.get("near_rc") != 0 or m.get("check_smoke_rc") != 0:
        return None, f"recovery near_rc {m.get('near_rc')} / check_smoke_rc {m.get('check_smoke_rc')} (both must be 0)"
    if not (os.path.isfile(q) and os.path.getsize(q) > 0 and guards_ok(q)):
        return None, f"{q} missing, empty or without integer guards"
    return q, None


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("FZ", "VB2"):
        print("usage: resolve_smoke_ok.py FZ|VB2", file=sys.stderr); sys.exit(2)
    p, why = resolve(sys.argv[1], os.environ.get("BB_OUT_DIR", os.path.join(HERE, "out")),
                     os.environ.get("BB_RECOVERY_DIR", os.path.join(HERE, "out_rescore_near_20261125")))
    if p is None:
        print(f"refusing: {why}", file=sys.stderr); sys.exit(1)
    print(p)


if __name__ == "__main__":
    main()
