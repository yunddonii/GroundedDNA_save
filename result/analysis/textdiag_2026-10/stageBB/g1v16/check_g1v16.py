"""G1V16 (2026-11-27; supervision 78e8d221 section 2, fa18c088 section 2): is the VB2 reference smoke, run 2026-11-25 07:03 on the tree BEFORE
the D-b apply (14:14), reproduced bit for bit by the same command on the CURRENT tree? Scope: one Flickr 2-epoch smoke (epochs 0-1) only;
it says nothing by itself about COCO / NUS or the full training horizon.
  check_g1v16.py --new RUN_DIR --ref RUN_DIR --new_log TRAIN_LOG --ref_log TRAIN_LOG --out JSON   (out written once; exit 0 only if all pass)
Checks (all must hold):
  A  the pinned G1V15 checker (gdna_bb_dev/.../tools/check_g1v15.py, imported from its path, unchanged) with a third arm "vb2" whose rules
     are exactly its fz rules: config keys(new) = keys(ref) + the 3 D-b keys at their defaults (value and type); every shared config key
     equal (run-location keys up to tag and date); log.csv every cell string-equal, real schema, epochs 0 and 1, finite train_* / val_*;
     model_state_dict and criterion_state_dict: same keys, every tensor equal, all floating tensors finite; exactly 32 clip_vision_suffix
     tensors, no clip_text_suffix tensor; runtime sidecar: same epoch (1) and effective epsilon; training log: no text-suffix / text-prefix
     line, the [clip-suffix] and [optimizer] message lists equal.
  B  args.txt (the F1 rule of check_vb2d0_v2, here between two VB2 runs): keys(new) = keys(ref) + exactly the 3 D-b keys, each at its
     default string; no reference key missing; every shared key equal except the run-location keys, each of which must name its own run
     directory (check_bb.run_location); the same dataset / setting directory segment.
A failure is reported as a failure: it does not make the earlier VB2 results a control by itself, and it never adds VB2 cells."""
import argparse
import importlib.util
import json
import os
import sys

TOOLS = "/home/yschoi/gdna_bb_dev/db_text_suffix_20261125/tools"
BB = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


G15 = _load("check_g1v15_pinned", os.path.join(TOOLS, "check_g1v15.py"))
CB = _load("check_bb_pinned_g1v16", os.path.join(BB, "check_bb.py"))
G15.NEW_KEYS["vb2"] = dict(G15.DB_KEYS)
ARM = "vb2"
NEW_TAG, REF_TAG = "td1_flickr_V6fK64apG0PSG1V16VB2SMK_s42", "td1_flickr_V6fK64apG0PSVB2SMK_s42"
DB_ARGS = {"clip_text_suffix": "False", "clip_text_suffix_lr": "1e-05", "train_clip_text_blocks": ""}


def args_check(new, ref, new_tag=NEW_TAG, ref_tag=REF_TAG):
    a, b = CB.args_raw(new), CB.args_raw(ref)
    probs = []
    pa, sa = CB.run_location(a, new, new_tag, "new")
    pb, sb = CB.run_location(b, ref, ref_tag, "ref")
    probs += pa + pb
    if sa is None or sb is None or sa != sb:
        probs.append(f"run directory segment: new {sa!r} vs ref {sb!r}")
    extra, missing = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if extra != sorted(DB_ARGS):
        probs.append(f"new args keys {extra} are not exactly the 3 D-b keys")
    if missing:
        probs.append(f"reference args keys missing in the new run: {missing}")
    for k, v in DB_ARGS.items():
        if a.get(k) != v:
            probs.append(f"{k}={a.get(k)!r}, expected the default {v!r}")
    for k in sorted(set(a) & set(b)):
        if k not in CB.LOC_KEYS and a[k] != b[k]:
            probs.append(f"{k}: new {a[k]!r} vs ref {b[k]!r}")
    return probs


def run(new, ref, new_log, ref_log):
    okA, info = G15.check(ARM, new, ref, new_log, ref_log)
    ok = {f"A {k}": v for k, v in okA.items()}
    pb = args_check(new, ref)
    ok["B args.txt: keys = reference + exactly the 3 D-b keys at their defaults; shared keys equal except run-location keys (each its own run)"] = not pb
    info["args_problems"] = pb[:20]
    return ok, info


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--new", "--ref", "--new_log", "--ref_log", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing")
        return 2
    ok, info = run(a.new, a.ref, a.new_log, a.ref_log)
    for k, v in ok.items():
        print(("PASS " if v else "FAIL ") + k)
    res = {"pass": bool(ok) and all(v is True for v in ok.values()), "arm": ARM, "checks": ok, "info": info, "new": a.new, "ref": a.ref,
           "scope": "one Flickr 2-epoch smoke (epochs 0-1); not COCO / NUS / the full horizon"}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "x"), indent=1, default=str)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
