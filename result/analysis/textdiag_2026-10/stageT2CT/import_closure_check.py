"""(2026-11-29, T2CT gate 1) static import-closure check: performs the G-mech harness's import block (and the extra module the SR
extraction imports, evaluation_siglip2) in the same order with the same sys.path inserts, WITHOUT building a model, reading a
checkpoint, a cache or any data; then requires every imported module file outside the Python environment to be in the PIN with the
same sha. The SR extraction's own closure is the 31-file list its attempt-2 sidecar recorded (already a PIN source). At run time the
harness repeats this check on its real imports (items I / I2).
Usage: GDNA_NUM_SEMANTIC_PARTS=5 CUDA_VISIBLE_DEVICES= import_closure_check.py PINS OUT.json"""
import hashlib
import json
import os
import sys

WT = "/home/yschoi/gdna_textdiag"
TD = WT + "/result/analysis/textdiag_2026-10"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    pins, out = sys.argv[1], sys.argv[2]
    if os.path.exists(out):
        print(f"{out} exists; refusing")
        return 2
    assert os.environ.get("GDNA_NUM_SEMANTIC_PARTS") == "5" and os.environ.get("CUDA_VISIBLE_DEVICES", "x") == ""
    sys.path.insert(0, WT)
    sys.path.insert(0, os.path.join(WT, "scripts"))
    sys.path.insert(0, os.path.join(TD, "stageRA"))
    import numpy  # noqa: F401
    import torch  # noqa: F401
    import model_siglip2  # noqa: F401
    import dataloaders  # noqa: F401
    import train_siglip2  # noqa: F401
    import extraction_siglip2  # noqa: F401
    from config import Config  # noqa: F401
    from dna_utils.runtime_state import apply_inference_epoch  # noqa: F401
    from slot_role_probe import parse_args_txt  # noqa: F401
    from slot_aware_projection import batch_global_first  # noqa: F401
    from torch.utils.data import Subset  # noqa: F401
    from val_split import carve_val_indices, get_train_labels  # noqa: F401
    import evaluation_siglip2  # noqa: F401  (sr_codes imports it)
    imp = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        rf = os.path.realpath(f)
        if rf.startswith(("/home/yschoi/.conda/", "/usr/", "/tmp/")) or not os.path.isfile(rf):
            continue
        imp[rf] = sha(rf)
    pm = {}
    for line in open(pins):
        h, p = line.rstrip("\n").split(None, 1)
        pm[os.path.realpath(p.strip())] = h
    unpinned = sorted(f for f in imp if f not in pm)
    bad = sorted(f for f in imp if f in pm and pm[f] != imp[f])
    rec = {"pass": not unpinned and not bad, "n_imported": len(imp), "unpinned": unpinned, "sha_mismatch": bad,
           "pins": [pins, sha(pins)], "imported": imp}
    json.dump(rec, open(out, "x"), indent=1)
    print(f"imported {len(imp)}, unpinned {len(unpinned)}, sha mismatch {len(bad)} -> {'PASS' if rec['pass'] else 'FAIL'}")
    for f in unpinned[:20]:
        print("  unpinned:", f)
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
