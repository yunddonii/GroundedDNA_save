"""TCSR checks (no model code here).

  entry  MANIFEST MANIFEST_SHA I           before extraction I: checkpoint bytes sha == manifest == run runtime record;
                                           runtime / args / config / reference files hash to the manifest; epoch 44;
                                           output absent. Exit 0 ok, 1 refused.
  verify MANIFEST MANIFEST_SHA I SIDECAR COMPAT PINS_JSON OUT
                                           after extraction I (sr_codes sidecar + sr_score --compat json):
    every entry (GATE): wrapper mode BIOG, device cpu, same run / epoch dir, checkpoint sha, epoch 44, n_query 1000 /
      n_gallery 9000, legacy mAP@R (extraction) == compat (scorer) within 1e-9, imported sources all pinned with equal sha;
    CTRL (GATE): every array of the new code file equals the attempt-2 code file (same keys, bitwise), and the legacy value
      equals the attempt-2 sidecar's within 1e-9 -- the current tree reproduces a validated SR extraction;
    BASE (REPORT ONLY): difference to the 10-30 stored BIOG record (predates the wrapper / projection edits);
    TC: historical comparison NA (no stored BIOG record).
    Writes OUT; exit 0 = every gate item passed, 1 = otherwise.
"""
import hashlib
import io
import json
import os
import sys

import numpy as np

TOL = 1e-9
N_Q, N_G, EPOCH = 1000, 9000, 44


class TCSRError(RuntimeError):
    pass


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_rel(path):
    parts = os.path.normpath(str(path)).split(os.sep)
    for i, x in enumerate(parts):
        if "+mscoco_setting1_" in x:
            return "/".join(parts[i:])
    return None


def load_manifest(path, expected_sha):
    if sha(path) != expected_sha:
        raise TCSRError("manifest sha256 differs from the fixed value")
    m = json.load(open(path))
    if m.get("schema") != "tcsr_manifest/1" or not m.get("entries"):
        raise TCSRError("manifest schema / entries invalid")
    return m


def entry_check(e):
    bad = []
    if sha(e["checkpoint"]) != e["checkpoint_sha256"]:
        bad.append("checkpoint bytes differ from the manifest record")
    rt = json.load(open(e["runtime"]))
    if sha(e["runtime"]) != e["runtime_sha256"]:
        bad.append("runtime sidecar changed")
    if rt.get("checkpoint_sha256") != e["checkpoint_sha256"]:
        bad.append("runtime record differs from the manifest")
    if int(rt.get("checkpoint_epoch_zero_based", -1)) != EPOCH:
        bad.append("runtime epoch is not 44")
    for k in ("args", "config"):
        if sha(e[k]) != e[f"{k}_sha256"]:
            bad.append(f"{k} changed")
    ref = e.get("reference") or {}
    if ref.get("kind") == "attempt2_code_gate":
        if sha(ref["code"]) != ref["code_sha256"] or sha(ref["sidecar"]) != ref["sidecar_sha256"]:
            bad.append("CTRL attempt-2 reference changed")
    elif ref.get("kind") == "historical_BIOG_report_only":
        if sha(ref["record"]) != ref["record_sha256"]:
            bad.append("BASE stored record changed")
    elif ref.get("kind") != "none":
        bad.append(f"unknown reference kind {ref.get('kind')!r}")
    if os.path.exists(e["out_npz"]):
        bad.append("output npz exists")
    return bad


def npz_arrays(path):
    with open(path, "rb") as f:
        raw = f.read()
    return dict(np.load(io.BytesIO(raw), allow_pickle=False))


def arrays_equal(a, b):
    if set(a) != set(b):
        return False, f"keys differ: {sorted(set(a) ^ set(b))}"
    for k in sorted(a):
        if a[k].dtype != b[k].dtype or a[k].shape != b[k].shape or not np.array_equal(a[k], b[k]):
            return False, f"array {k} differs"
    return True, "all arrays equal"


def verify(e, side, comp, pinned, new_arrays=None, ref_arrays=None):
    v_leg = side.get("legacy_mAP_at_R")
    v_cmp = (comp.get("compat") or {}).get("legacy_mAP_at_R")
    gate = {
        "wrapper_mode_BIOG": (side.get("wrapper") or {}).get("mode") == "BIOG",
        "device_cpu": side.get("device") == "cpu",
        "same_run_epoch_dir": run_rel(side.get("result_dir", "")) is not None and run_rel(side.get("result_dir", "")) == run_rel(e["epoch_dir"]),
        "checkpoint_sha_equal": side.get("checkpoint_sha256") == e["checkpoint_sha256"],
        "epoch_44": side.get("epoch") == EPOCH,
        "n_query_1000": side.get("n_query") == N_Q,
        "n_gallery_9000": side.get("n_gallery") == N_G,
        "legacy_vs_compat": v_leg is not None and v_cmp is not None and abs(v_leg - v_cmp) <= TOL,
    }
    imp = side.get("imported_sources") or {}
    unpinned = sorted(p for p, h in imp.items() if pinned.get(p) != h)
    gate["imported_sources_recorded"] = bool(imp)
    gate["imported_sources_pinned"] = not unpinned
    report = {}
    ref = e.get("reference") or {}
    if ref.get("kind") == "attempt2_code_gate":
        ok, why = arrays_equal(new_arrays or {}, ref_arrays or {}) if new_arrays is not None and ref_arrays is not None else (False, "arrays not given")
        gate["ctrl_arrays_equal_attempt2"] = ok
        gate["ctrl_legacy_equal_attempt2"] = v_leg is not None and abs(v_leg - ref["legacy_mAP_at_R"]) <= TOL
        report["ctrl_arrays"] = why
    elif ref.get("kind") == "historical_BIOG_report_only":
        st = ref["eval_mAP_at_R"]
        report["historical_BIOG"] = {"stored": st, "legacy_in_extraction": v_leg,
                                     "diff": None if v_leg is None else v_leg - st,
                                     "equal_within_tol": v_leg is not None and abs(v_leg - st) <= TOL,
                                     "note": ref.get("note")}
    else:
        report["historical"] = "NA (no stored BIOG record)"
    return {"name": e["name"], "values": {"legacy_in_extraction": v_leg, "sr_compat": v_cmp}, "gate": gate,
            "report": report, "unpinned_imports": unpinned, "pass": all(gate.values()), "tol": TOL}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        cmd = argv[0]
        if cmd == "entry":
            man, msha, i = argv[1], argv[2], int(argv[3])
            e = load_manifest(man, msha)["entries"][i]
            bad = entry_check(e)
            if bad:
                print(f"[tcsr-check] {e['name']}: refused: {bad}", file=sys.stderr)
                return 1
            print(f"[tcsr-check] {e['name']}: identity ok")
            return 0
        if cmd == "verify":
            man, msha, i, side_p, comp_p, pins_p, out = argv[1], argv[2], int(argv[3]), argv[4], argv[5], argv[6], argv[7]
            e = load_manifest(man, msha)["entries"][i]
            pinned = json.load(open(pins_p))["sources"]
            new_a = ref_a = None
            if (e.get("reference") or {}).get("kind") == "attempt2_code_gate":
                new_a, ref_a = npz_arrays(e["out_npz"]), npz_arrays(e["reference"]["code"])
            res = verify(e, json.load(open(side_p)), json.load(open(comp_p)), pinned, new_a, ref_a)
            with open(out, "w") as f:
                json.dump(res, f, indent=1)
            print(json.dumps({"name": res["name"], "pass": res["pass"], "values": res["values"], "report": res["report"]}))
            return 0 if res["pass"] else 1
        raise TCSRError(f"unknown command {cmd!r}")
    except (TCSRError, OSError, ValueError, KeyError, IndexError) as ex:
        print(f"[tcsr-check] refused: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
