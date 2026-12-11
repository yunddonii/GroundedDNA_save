"""Field-by-field change record of the SR extraction manifests (audit_SR_attempt1_path_failure_recovery_20261125 §4):
out/extract_manifest_v1.json (attempt 1, as run) -> out/extract_manifest.json (after the path fix) ->
out/extract_manifest_attempt2_20261125.json (attempt 2). Reads only; writes the record given by --out.
Usage: attempt2_change_record.py --out attempt2_manifest_changes_20261125.json
"""
import argparse
import hashlib
import json
import os

S = os.path.dirname(os.path.abspath(__file__))
FILES = {"v1": os.path.join(S, "out", "extract_manifest_v1.json"),
         "current": os.path.join(S, "out", "extract_manifest.json"),
         "attempt2": os.path.join(S, "out", "extract_manifest_attempt2_20261125.json")}
PINS = {"v1": os.path.join(S, "PINS_SR_v1.json"), "current": os.path.join(S, "PINS_SR.json"),
        "attempt2": os.path.join(S, "PINS_SR_attempt2_20261125.json")}


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def diff(a, b, path=""):
    """List of (path, a, b) for every leaf that differs (dicts by key, lists by index)."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            out += diff(a.get(k, "<absent>"), b.get(k, "<absent>"), f"{path}.{k}" if path else k)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{path}[{i}]")
    elif a != b:
        out.append((path, a, b))
    return out


def summarise(d):
    """Group entry-level paths by field name so 21 out_npz changes read as one class."""
    classes = {}
    for p, _, _ in d:
        key = p
        if p.startswith("entries["):
            key = "entries[*]." + p.split("].", 1)[1]
        classes[key] = classes.get(key, 0) + 1
    return classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = {k: json.load(open(p)) for k, p in FILES.items()}
    rec = {"files": {k: {"path": p, "sha256": sha(p)} for k, p in FILES.items()},
           "pins": {k: {"path": p, "sha256": sha(p)} for k, p in PINS.items()},
           "pins_attempt2_byte_identical_to_current": sha(PINS["attempt2"]) == sha(PINS["current"]),
           "n_entries": {k: len(v["entries"]) for k, v in m.items()}}
    for x, y in (("v1", "current"), ("current", "attempt2"), ("v1", "attempt2")):
        d = diff(m[x], m[y])
        rec[f"{x}_to_{y}"] = {"n_differences": len(d), "classes": summarise(d),
                              "differences": [{"field": p, x: va, y: vb} for p, va, vb in d]}
    same = all(m["attempt2"]["entries"][i][k] == m["v1"]["entries"][i][k]
               for i in range(len(m["v1"]["entries"])) for k in m["v1"]["entries"][i] if k != "out_npz")
    rec["attempt2_entries_equal_v1_except_out_npz"] = same
    rec["attempt2_output_dir"] = os.path.join(S, "out", "codes_attempt2_20261125")
    rec["attempt2_output_dir_listing"] = sorted(os.listdir(rec["attempt2_output_dir"]))
    rec["record_by_sha256"] = sha(os.path.abspath(__file__))
    json.dump(rec, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: (v["classes"] if isinstance(v, dict) and "classes" in v else v)
                      for k, v in rec.items() if k not in ("files", "pins")}, indent=1, default=str))


if __name__ == "__main__":
    main()
