"""VB2D0 SR checks (2026-11-27; a copy of stageSR/tcrtsr/tcrtsr_check.py 91668fb7 with: the vb2d0_sr_manifest/1 schema; three
datasets (run folders +mscoco / +nuswide / +flickr25k; n_query / n_gallery from each entry: COCO 1000 / 9000, NUS 1050 / 9450, Flickr
500 / 4500); a reference kind "mideval_gate" for the FZ / VB2 / VB2D0 suffix-path entries: the D-a mideval file of the same epoch
checkpoint is pinned and unchanged, and the GATE requires legacy mAP@R (extraction) == its eval_mAP_at_R within 1e-9 (besides == compat).
Diff: vb2d0_sr_check_vs_tcrtsr.diff.)
TCRTSR checks (no model code). Copy of stageSR/tcsr/tcsr_check.py (0a769601) with three changes, see tcrtsr_check_vs_tcsr.diff:
(1) the epoch is the entry's own manifest field ("epoch": 44, 19 or 4) instead of the constant 44 (entry and verify);
(2) the manifest schema is tcrtsr_manifest/1 and a new entry's reference kind may be "new_run";
(3) a new command `static` checks EVERY entry before any extraction (supervision 41f9502c / 26886a69 / 7be57596): for each entry
    file bytes sha == runtime sidecar sha == manifest sha == PIN sha (checkpoint), runtime / args / config / reference files equal
    to their manifest and PIN records, runtime epoch == entry epoch, output absent. It reports every failure (it does not stop at
    the first) and exits 1 if any entry fails, so a stale record in a LATER entry stops the run with zero extractions.

  static MANIFEST MANIFEST_SHA PINS_TXT     all entries, before extraction 1. Exit 0 ok, 1 refused.
  entry  MANIFEST MANIFEST_SHA I            before extraction I (same identity items for entry I). Exit 0 ok, 1 refused.
  verify MANIFEST MANIFEST_SHA I SIDECAR COMPAT PINS_JSON OUT
    every entry (GATE): wrapper mode BIOG, device cpu, same run / epoch dir, checkpoint sha, epoch == entry epoch,
      n_query 1000 / n_gallery 9000, legacy mAP@R (extraction) == compat (scorer) within 1e-9, imported sources all pinned;
    CTRL (GATE): every array equals the attempt-2 code file (bitwise) and the legacy value equals the attempt-2 sidecar's;
    new runs: no historical reference (report "new run").
"""
import hashlib
import io
import json
import os
import sys

import numpy as np

TOL = 1e-9
N_Q, N_G = 1000, 9000
SCHEMA = "vb2d0_sr_manifest/1"


class VB2D0SRError(RuntimeError):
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
        if any(f"+{d}_setting1_" in x for d in ("mscoco", "nuswide", "flickr25k")):
            return "/".join(parts[i:])
    return None


def load_manifest(path, expected_sha):
    if sha(path) != expected_sha:
        raise VB2D0SRError("manifest sha256 differs from the fixed value")
    m = json.load(open(path))
    if m.get("schema") != SCHEMA or not m.get("entries"):
        raise VB2D0SRError("manifest schema / entries invalid")
    return m


def entry_epoch(e):
    ep = e.get("epoch")
    if not isinstance(ep, int) or isinstance(ep, bool) or ep < 0:
        raise VB2D0SRError(f"{e.get('name')}: invalid epoch {ep!r}")
    return ep


def entry_check(e):
    bad = []
    ep = entry_epoch(e)
    if sha(e["checkpoint"]) != e["checkpoint_sha256"]:
        bad.append("checkpoint bytes differ from the manifest record")
    rt = json.load(open(e["runtime"]))
    if sha(e["runtime"]) != e["runtime_sha256"]:
        bad.append("runtime sidecar changed")
    if rt.get("checkpoint_sha256") != e["checkpoint_sha256"]:
        bad.append("runtime record differs from the manifest")
    if int(rt.get("checkpoint_epoch_zero_based", -1)) != ep:
        bad.append(f"runtime epoch is not {ep}")
    for k in ("args", "config"):
        if sha(e[k]) != e[f"{k}_sha256"]:
            bad.append(f"{k} changed")
    ref = e.get("reference") or {}
    if ref.get("kind") == "attempt2_code_gate":
        if sha(ref["code"]) != ref["code_sha256"] or sha(ref["sidecar"]) != ref["sidecar_sha256"]:
            bad.append("CTRL attempt-2 reference changed")
    elif ref.get("kind") == "mideval_gate":
        if sha(ref["mideval"]) != ref["mideval_sha256"]:
            bad.append("mideval reference changed")
    else:
        bad.append(f"unknown reference kind {ref.get('kind')!r}")
    if os.path.exists(e["out_npz"]):
        bad.append("output npz exists")
    return bad


def pins_txt(path):
    d = {}
    for line in open(path):
        line = line.rstrip("\n")
        if line:
            h, p = line.split("  ", 1)
            if p in d and d[p] != h:
                raise VB2D0SRError(f"two different PIN hashes for {p}")
            d[p] = h
    return d


def static_check(m, pins):
    """Every entry, before any extraction: manifest == file == runtime sidecar == PIN, plus entry_check. Returns {name: [problems]}."""
    out = {}
    seen = {}
    for e in m["entries"]:
        bad = []
        try:
            bad += entry_check(e)
        except (OSError, ValueError, KeyError, VB2D0SRError) as ex:
            bad.append(f"entry check error: {type(ex).__name__}: {ex}")
        for path_k, sha_k in (("checkpoint", "checkpoint_sha256"), ("runtime", "runtime_sha256"), ("args", "args_sha256"),
                              ("config", "config_sha256")):
            p = e.get(path_k)
            if p not in pins:
                bad.append(f"{path_k} not pinned")
            elif pins[p] != e.get(sha_k):
                bad.append(f"{path_k}: PIN sha differs from the manifest")
            if p in seen and seen[p] != e.get(sha_k):
                bad.append(f"{path_k}: another entry expects a different sha for the same path")
            seen.setdefault(p, e.get(sha_k))
        ref = e.get("reference") or {}
        if ref.get("kind") == "attempt2_code_gate":
            for path_k, sha_k in (("code", "code_sha256"), ("sidecar", "sidecar_sha256")):
                if pins.get(ref.get(path_k)) != ref.get(sha_k):
                    bad.append(f"CTRL {path_k}: PIN sha differs from the manifest")
        if ref.get("kind") == "mideval_gate" and pins.get(ref.get("mideval")) != ref.get("mideval_sha256"):
            bad.append("mideval reference: PIN sha differs from the manifest")
        out[e["name"]] = bad
    names = [e["name"] for e in m["entries"]]
    if len(set(names)) != len(names):
        out["_manifest"] = ["duplicate entry names"]
    outs = [e["out_npz"] for e in m["entries"]]
    if len(set(outs)) != len(outs):
        out.setdefault("_manifest", []).append("duplicate output paths")
    return out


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
    ep = entry_epoch(e)
    v_leg = side.get("legacy_mAP_at_R")
    v_cmp = (comp.get("compat") or {}).get("legacy_mAP_at_R")
    gate = {
        "wrapper_mode_BIOG": (side.get("wrapper") or {}).get("mode") == "BIOG",
        "device_cpu": side.get("device") == "cpu",
        "same_run_epoch_dir": run_rel(side.get("result_dir", "")) is not None and run_rel(side.get("result_dir", "")) == run_rel(e["epoch_dir"]),
        "checkpoint_sha_equal": side.get("checkpoint_sha256") == e["checkpoint_sha256"],
        "epoch_equal": side.get("epoch") == ep,
        "n_query_as_entry": side.get("n_query") == e["n_query"],
        "n_gallery_as_entry": side.get("n_gallery") == e["n_gallery"],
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
    elif ref.get("kind") == "mideval_gate":
        gate["legacy_equal_mideval"] = v_leg is not None and abs(v_leg - ref["eval_mAP_at_R"]) <= TOL
        report["mideval"] = {"path": ref["mideval"], "eval_mAP_at_R": ref["eval_mAP_at_R"]}
    else:
        gate["known_reference_kind"] = False
    return {"name": e["name"], "epoch": ep, "values": {"legacy_in_extraction": v_leg, "sr_compat": v_cmp}, "gate": gate,
            "report": report, "unpinned_imports": unpinned, "pass": all(gate.values()), "tol": TOL}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        cmd = argv[0]
        if cmd == "static":
            man, msha, pins_p = argv[1], argv[2], argv[3]
            m = load_manifest(man, msha)
            res = static_check(m, pins_txt(pins_p))
            bad = {k: v for k, v in res.items() if v}
            for k, v in res.items():
                print(f"[vb2d0-sr-check] static {k}: {'ok' if not v else 'REFUSED ' + str(v)}")
            if bad:
                print(f"[vb2d0-sr-check] static: {len(bad)} of {len(res)} entries refused; nothing may run", file=sys.stderr)
                return 1
            print(f"[vb2d0-sr-check] static: all {len(res)} entries ok")
            return 0
        if cmd == "entry":
            man, msha, i = argv[1], argv[2], int(argv[3])
            e = load_manifest(man, msha)["entries"][i]
            bad = entry_check(e)
            if bad:
                print(f"[vb2d0-sr-check] {e['name']}: refused: {bad}", file=sys.stderr)
                return 1
            print(f"[vb2d0-sr-check] {e['name']}: identity ok")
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
        raise VB2D0SRError(f"unknown command {cmd!r}")
    except (VB2D0SRError, OSError, ValueError, KeyError, IndexError) as ex:
        print(f"[vb2d0-sr-check] refused: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
