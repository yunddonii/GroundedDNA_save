"""Static check of the real NF manifest before the one-shot run. No extraction, no model build, no forward, no scoring.
Checks: every listed checkpoint passes the guard and its bytes hash to the manifest value; features / meta / image ids /
template / our code files hash to the manifest values; each template population maps to train-split cache rows with exact
opt_train / validation membership; our three code files share the template population and their labels equal the annotation
labels; the COCO control inputs hash to their records; no path holds a forbidden fragment; the output directory is absent;
the original /data training caches are probed read-only (recorded, not required).
Usage: nf_static_check.py --manifest M.json --manifest_sha256 H --out_dir DIR --report REPORT.json
"""
import argparse
import io
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nf_common as N  # noqa: E402
import nf_extract as X  # noqa: E402
C, D, SC = N.C, N.D, N.SC


def probe(path, seconds=20):
    try:
        r = subprocess.run(["timeout", str(seconds), "head", "-c", "1", path], capture_output=True, timeout=seconds + 5)
        return {"path": path, "rc": r.returncode, "readable": r.returncode == 0 and len(r.stdout) == 1,
                "stderr": r.stderr.decode(errors="replace")[:200]}
    except Exception as e:  # noqa: BLE001
        return {"path": path, "rc": None, "readable": False, "stderr": repr(e)[:200]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--manifest_sha256", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args(argv)
    man = json.loads(C.read_checked(a.manifest, a.manifest_sha256, "manifest"))
    problems, checks = [], {}

    def ok(name, cond, detail=""):
        checks[name] = bool(cond)
        if not cond:
            problems.append(f"{name} {detail}".strip())

    ok("out_dir_absent", not os.path.exists(a.out_dir), a.out_dir)
    for ds, dsm in man["datasets"].items():
        sub = dsm["substitute_features"]
        for k in ("path", "meta", "image_ids"):
            key = "sha256" if k == "path" else f"{k}_sha256"
            ok(f"{ds}:{k}_sha", C.sha(C.guard_path(sub[k], k)) == sub[key])
        meta = json.loads(C.read_checked(sub["meta"], sub["meta_sha256"], "meta"))
        try:
            N.check_identity(meta, ds)
            ok(f"{ds}:identity", True)
        except C.SRBError as e:
            ok(f"{ds}:identity", False, str(e))
        image_ids = json.loads(C.read_checked(sub["image_ids"], sub["image_ids_sha256"], "image_ids"))
        opt_rows, all_rows = np.load(sub["opt_train_rows"]), np.load(sub["train_all_rows"])
        ok(f"{ds}:rows_sha", C.sha_rows(opt_rows) == sub["opt_train_rows_sha256"] and
           C.sha_rows(all_rows) == sub["train_all_rows_sha256"])
        try:
            raw = C.read_checked(dsm["template"]["path"], dsm["template"]["sha256"], "template")
            pop, qc, gc = X.load_population(raw, image_ids, opt_rows, all_rows, ds)
            ok(f"{ds}:population", True)
        except Exception as e:  # noqa: BLE001
            ok(f"{ds}:population", False, repr(e))
        paths, lab = D.train_split(ds)
        named = {}
        for n, rec in dsm["ours"].items():
            raw = C.read_checked(rec["path"], rec["sha256"], n)
            z = dict(np.load(io.BytesIO(raw)))
            named[n] = z
            q, g = SC.check_internal(z, paths, D.DS_ROOT[ds], n)
            ok(f"{ds}:{n}:labels", np.array_equal(z["q_labels"].astype(np.int8), lab[q]) and
               np.array_equal(z["g_labels"].astype(np.int8), lab[g]))
            ok(f"{ds}:{n}:sidecar_sha", C.sha(rec["sidecar"]) == rec["sidecar_sha256"])
        try:
            SC.check_same_population(named, paths, D.DS_ROOT[ds])
            ok(f"{ds}:ours_same_population", True)
        except Exception as e:  # noqa: BLE001
            ok(f"{ds}:ours_same_population", False, repr(e))
        n_listed = 0
        for method, m in dsm["methods"].items():
            for role in ("estar", "final"):
                e = m[role]
                if e.get("status") != "listed":
                    continue
                n_listed += 1
                try:
                    p = N.guard_checkpoint(e["path"], ds)
                    ok(f"{ds}:{method}_{role}:ckpt_sha", C.sha(p) == e["sha256"])
                except C.SRBError as ex:
                    ok(f"{ds}:{method}_{role}:guard", False, str(ex))
        ok(f"{ds}:n_listed", n_listed == dsm["n_listed"] == dsm["expected_counts"]["listed"])
        ec = dsm["expected_counts"]
        ok(f"{ds}:row_rules", ec["estar_listed"] == len(dsm["methods"]) and
           all(dsm["methods"][k]["final"]["status"] == "same_as_estar" for k in ec["final_same_as_estar"]) and
           all(dsm["methods"][k]["final"]["status"] == "NA" for k in ec["final_NA"]))
        for k in ("train_txt",):
            ok(f"{ds}:{k}_sha", C.sha(sub[k]) == sub[f"{k}_sha256"])
        for k in ("opt_train_rows", "train_all_rows"):
            ok(f"{ds}:{k}_file_sha", C.sha(sub[k]) == sub[f"{k}_file_sha256"])
        checks[f"{ds}:original_cache_probe"] = probe(os.path.join(N.ORIG_CACHE[ds], "meta.json"))
    c = man["control"]
    cs = c["substitute_features"]
    for row, e in c["rows"].items():
        ok(f"control:{row}:ckpt_sha", C.sha(N.guard_checkpoint(e["path"], "coco")) == e["sha256"])
        ok(f"control:{row}:expected_npz_sha", C.sha(e["expected_npz"]) == e["expected_npz_sha256"])
    ok("control:rows", sorted(c["rows"]) == ["cibhash_estar", "cibhash_final"])
    ok("control:template_sha", C.sha(c["template"]) == c["template_sha256"])
    ok("control:features_sha", C.sha(cs["path"]) == cs["sha256"])
    ok("control:meta_sha", C.sha(cs["meta"]) == cs["meta_sha256"])
    ok("control:image_ids_sha", C.sha(cs["image_ids"]) == cs["image_ids_sha256"])
    for k in ("opt_train_rows", "train_all_rows"):
        ok(f"control:{k}_file_sha", C.sha(cs[k]) == cs[f"{k}_file_sha256"])
    for n, rec in c["ours"].items():
        ok(f"control:{n}:sha", C.sha(rec["path"]) == rec["sha256"])
    for k, rec in c["expected_values"].items():
        ok(f"control:{k}_sha", C.sha(rec["path"]) == rec["sha256"])
    opened = [e["path"] for e in c["rows"].values()] + [e["expected_npz"] for e in c["rows"].values()]
    opened += [c["template"], cs["path"], cs["meta"], cs["image_ids"]] + [r["path"] for r in c["ours"].values()]
    for d in man["datasets"].values():
        sub = d["substitute_features"]
        opened += [sub["path"], sub["meta"], sub["image_ids"], sub["opt_train_rows"], sub["train_all_rows"], d["template"]["path"]]
        opened += [r["path"] for r in d["ours"].values()] + [r["sidecar"] for r in d["ours"].values()]
    bad = []
    for p in opened:
        try:
            C.guard_path(p, "static")
        except C.SRBError as ex:
            bad.append(str(ex))
    ok("no_forbidden_path_opened", not bad, str(bad[:3]))
    blob = json.dumps(man)
    listed_paths = [e["path"] for d in man["datasets"].values() for m in d["methods"].values()
                    for e in (m["estar"], m["final"]) if e.get("status") == "listed"] + [e["path"] for e in c["rows"].values()]
    ok("no_refit_checkpoint_listed", not any("refit" in p for p in listed_paths))
    rep = {"pass": not problems, "problems": problems, "checks": checks, "manifest_sha256": a.manifest_sha256,
           "n_checkpoints": len(listed_paths), "manifest_blob_bytes": len(blob)}
    json.dump(rep, open(a.report, "w"), indent=1, default=str)
    print(json.dumps({"pass": rep["pass"], "n_checks": len(checks), "problems": problems[:5]}))
    return 0 if not problems else 5


if __name__ == "__main__":
    sys.exit(main())
