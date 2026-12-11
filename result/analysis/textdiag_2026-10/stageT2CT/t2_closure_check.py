"""(2026-11-30, T2CT T2 cells) static import closure of the two tool processes run_t2ct_t2.sh starts besides the trainer: `gen_t2ct.py
--check` and `check_t2ct_t2.py` (preflight / gate, incl. the torch import of its checkpoint stage and check_t2ct_gnest -> stageTCX/nest_gate
-> stageCK/compact_save). Loads the two files the way the runner runs them (module spec from stageT2CT, the generator's own imports, the
applied tree's config parser), builds no model and reads no checkpoint, cache or data; then requires every imported module file outside
the Python environment to be in the PIN with the same sha. The trainer closure is checked by import_closure_check.py.
Usage: GDNA_NUM_SEMANTIC_PARTS=5 CUDA_VISIBLE_DEVICES= t2_closure_check.py PINS OUT.json"""
import hashlib
import importlib.util
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    pins, out = sys.argv[1], sys.argv[2]
    if os.path.exists(out):
        print(f"{out} exists; refusing")
        return 2
    assert os.environ.get("GDNA_NUM_SEMANTIC_PARTS") == "5" and os.environ.get("CUDA_VISIBLE_DEVICES", "x") == ""
    import torch  # noqa: F401  (the checker's checkpoint stage imports it)
    gen = _mod("gen_t2ct_closure", os.path.join(HERE, "gen_t2ct.py"))
    sys.path.insert(0, "/home/yschoi/gdna_textdiag")
    from config import Config  # noqa: F401  (gen_t2ct.check imports the applied tree's parser)
    chk = _mod("check_t2ct_t2_closure", os.path.join(HERE, "check_t2ct_t2.py"))
    # modules loaded by file spec (gen_tcx, check_t2ct_gnest, nest_gate, ...) are not in sys.modules: follow module objects reachable
    # from sys.modules and from the two loaded files through their attributes
    seen, todo = {}, [m for k, m in list(sys.modules.items()) if k != "__main__"] + [gen, chk]
    while todo:
        m = todo.pop()
        if not isinstance(m, types.ModuleType) or id(m) in seen:
            continue
        seen[id(m)] = m
        f = getattr(m, "__file__", None) or ""
        if f and not os.path.realpath(f).startswith(("/home/yschoi/.conda/", "/usr/")):
            todo.extend(v for v in vars(m).values() if isinstance(v, types.ModuleType))
    me = os.path.realpath(os.path.abspath(__file__))
    imp = {}
    for m in seen.values():
        f = getattr(m, "__file__", None)
        if not f:
            continue
        rf = os.path.realpath(f)
        if rf == me or rf.startswith(("/home/yschoi/.conda/", "/usr/", "/tmp/")) or not os.path.isfile(rf):
            continue
        imp[rf] = sha(rf)
    pm = {}
    for line in open(pins):
        h, p = line.rstrip("\n").split(None, 1)
        pm[os.path.realpath(p.strip())] = h
    unpinned = sorted(f for f in imp if f not in pm)
    bad = sorted(f for f in imp if f in pm and pm[f] != imp[f])
    rec = {"pass": not unpinned and not bad and len(gen.commands()) == 29, "n_imported": len(imp), "unpinned": unpinned,
           "sha_mismatch": bad, "pins": [pins, sha(pins)], "imported": imp}
    json.dump(rec, open(out, "x"), indent=1)
    print(f"imported {len(imp)}, unpinned {len(unpinned)}, sha mismatch {len(bad)} -> {'PASS' if rec['pass'] else 'FAIL'}")
    for f in unpinned[:20]:
        print("  unpinned:", f)
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
