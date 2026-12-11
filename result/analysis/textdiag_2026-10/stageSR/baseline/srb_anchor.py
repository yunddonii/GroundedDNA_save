"""SRB-s42 OH same-feature anchor: compare the NEW OH epoch-199 extraction (substitute features, srb_extract) with the OLD
2026-11-09 OH epoch-199 bits (original training-cache features, rule z > 0; extract_oh_matched.py:88,96).

Order fixed by the supervision (2026-11-25 22:1x; wording 22:51):
  (1) new z>0 vs old z>0  -> same checkpoint and threshold, ORIGINAL-feature path vs SUBSTITUTE-feature path. The old run's
      batching / threads / row order also differed, so this is not claimed to be a pure feature effect
  (2) new z>0 vs new z>=0 -> the threshold-rule effect alone, inside the new features (= new exact zeros)
  (3) new z>=0 vs old z>0 -> mixed (feature change + rule change); reported as mixed
The old pre-sign values were not saved, so nothing is claimed about the old exact-zero count or an old >= 0
counterfactual. This is one head's measurement; it bounds no other head, and no success threshold is set on it.
Linking (22:51 §3): the new npz bytes read must hash to new_sidecar.npz_sha256 and the old npz bytes to
old_audit.output_sha256 (both required); required keys, shapes, 0/1 bit values and pre-sign consistency are checked.
Usage: srb_anchor.py --new NEW.npz --new_sidecar NEW.json --out OUT.json
"""
import argparse
import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import srb_common as C  # noqa: E402
import sr_data as D  # noqa: E402
import sr_score as SC  # noqa: E402


def flips(a, b):
    a = np.asarray(a, np.uint8)
    b = np.asarray(b, np.uint8)
    if a.shape != b.shape:
        raise C.SRBError(f"shape {a.shape} != {b.shape}")
    d = a != b
    per_row = d.sum(1)
    return {"n_rows": int(a.shape[0]), "n_bits": int(a.size), "flipped_bits": int(d.sum()),
            "flipped_bit_rate": float(d.mean()), "rows_with_any_flip": int((per_row > 0).sum()),
            "rows_with_any_flip_rate": float((per_row > 0).mean()),
            "flips_per_row_hist": {int(k): int(v) for k, v in zip(*np.unique(per_row, return_counts=True))},
            "per_bit_flip_rate": [float(x) for x in d.mean(0)]}


def align_old(old, new_paths, side_key):
    """Old rows ordered like the new population (by image id = canonical relative path). Exact same id set required."""
    ids = [str(x) for x in old[f"{side_key}_image_ids"]]
    if len(set(ids)) != len(ids):
        raise C.SRBError(f"old {side_key}: duplicate image ids")
    pos = {s: i for i, s in enumerate(ids)}
    canon = SC.canonical_paths(new_paths, D.DS_ROOT["coco"])
    if set(canon) != set(ids) or len(canon) != len(ids):
        raise C.SRBError(f"old {side_key} image ids differ from the new population")
    return np.asarray([pos[p] for p in canon], dtype=np.int64)


def load_linked(new_path, new_side, old_path, old_audit):
    """Read each npz ONCE; its sha256 must equal the record that describes it (sidecar / audit)."""
    new = dict(np.load(io.BytesIO(C.read_checked(new_path, new_side.get("npz_sha256"), "new npz (sidecar npz_sha256)"))))
    old = dict(np.load(io.BytesIO(C.read_checked(old_path, old_audit.get("output_sha256"), "old npz (audit output_sha256)"))))
    return new, old


def check_arrays(new, old):
    nq, ng = len(new.get("q_paths", [])), len(new.get("g_paths", []))
    need_new = {"q_z": (nq, C.N_BITS), "g_z": (ng, C.N_BITS), "q_bits": (nq, C.N_BITS), "g_bits": (ng, C.N_BITS),
                "q_bits_gt0": (nq, C.N_BITS), "g_bits_gt0": (ng, C.N_BITS)}
    need_old = {"heldout_raw_bits": (nq, C.N_BITS), "train_raw_bits": (ng, C.N_BITS),
                "heldout_image_ids": (nq,), "train_image_ids": (ng,)}
    for side, need, z in (("new", need_new, new), ("old", need_old, old)):
        for k, shp in need.items():
            if k not in z:
                raise C.SRBError(f"{side} npz lacks {k}")
            if tuple(np.shape(z[k])) != shp:
                raise C.SRBError(f"{side} {k} shape {np.shape(z[k])} != {shp}")
            if k.endswith(("bits", "bits_gt0")) and not np.isin(z[k], (0, 1)).all():
                raise C.SRBError(f"{side} {k} has values outside {{0, 1}}")
    for k in ("q_z", "g_z"):
        if not np.isfinite(new[k]).all():
            raise C.SRBError(f"new {k} is not finite")


def compare(new, new_side, old, old_audit):
    if new_side.get("method") != "oh" or new_side.get("epoch") != 199:
        raise C.SRBError("the anchor is OH epoch 199 only")
    if old_audit.get("checkpoint_sha256") != new_side.get("checkpoint_sha256"):
        raise C.SRBError("old and new OH extractions do not come from the same checkpoint bytes")
    check_arrays(new, old)
    out = {"label": C.LABEL, "checkpoint_sha256": new_side["checkpoint_sha256"],
           "old": {"features": old_audit.get("oh_cache"), "rule": "z > 0", "pre_sign_saved": False},
           "new": {"features": new_side.get("features"), "features_sha256": new_side.get("features_sha256")},
           "scope": "one head (OH e199); not a bound for any other head; old exact zeros unknown"}
    for side, old_key in (("q", "heldout"), ("g", "train")):
        idx = align_old(old, new[f"{side}_paths"], old_key)
        old_bits = np.asarray(old[f"{old_key}_raw_bits"])[idx]
        z = np.asarray(new[f"{side}_z"])
        gt0, native = C.gt0_bits(z), C.native_bits(z)
        if not np.array_equal(gt0, new[f"{side}_bits_gt0"]) or not np.array_equal(native, new[f"{side}_bits"]):
            raise C.SRBError(f"{side}: stored new bits disagree with their pre-sign values")
        name = "query(validation)" if side == "q" else "gallery(opt_train)"
        out[name] = {"1_same_checkpoint_threshold__original_vs_substitute_feature_path__new_gt0_vs_old_gt0": {
                         **flips(gt0, old_bits),
                         "note": "old run batching / threads / row order also differed; not a pure feature effect"},
                     "2_rule_change_inside_new__new_gt0_vs_new_ge0": {**flips(gt0, native), "exact_zero": int((z == 0).sum())},
                     "3_mixed__new_ge0_vs_old_gt0": flips(native, old_bits)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--new_sidecar", required=True)
    ap.add_argument("--old", default=C.OH_OLD_NPZ)
    ap.add_argument("--old_audit", default=C.OH_OLD_AUDIT)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise C.SRBError(f"{a.out} exists")
    deps = C.production_modules()
    new_side, old_audit = C.load_json(a.new_sidecar), C.load_json(a.old_audit)
    new, old = load_linked(a.new, new_side, a.old, old_audit)
    res = compare(new, new_side, old, old_audit)
    res["dependencies"] = deps
    res["inputs"] = {k: {"path": p, "sha256": C.sha(p)} for k, p in
                     (("new", a.new), ("new_sidecar", a.new_sidecar), ("old", a.old), ("old_audit", a.old_audit))}
    res["tool_sha256"] = {"srb_anchor": C.sha(os.path.abspath(__file__)), "srb_common": C.sha(C.__file__)}
    with open(a.out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
