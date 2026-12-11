#!/usr/bin/env python
"""Read-only tabulation of the SR attempt-2 extraction outputs (2026-11-25).

For each manifest entry: stored / extraction-time / compat mAP@R and their
differences, the V4 item results, and independent re-checks:
  - npz bytes sha256 == sidecar npz_sha256 == compat input sha256
  - sidecar checkpoint sha / epoch / n_query / n_gallery == manifest
  - every imported source path is in PINS_SR_attempt2 and its CURRENT file
    sha256 equals the pin and the sidecar record
  - each entry log has no Traceback
Writes out/V4_ATTEMPT2_TABLE.{md,json}. Does not open checkpoints or caches.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out", "codes_attempt2_20261125")
MANIFEST = os.path.join(HERE, "out", "extract_manifest_attempt2_20261125.json")
PINS = os.path.join(HERE, "PINS_SR_attempt2_20261125.json")
TOL = 1e-9


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    man = json.load(open(MANIFEST))
    pins = json.load(open(PINS))["sources"]
    file_sha_cache = {}
    rows, problems = [], []
    for e in man["entries"]:
        stem = f"{e['arm']}_{e['dataset']}_s{e['seed']}"
        p = {k: os.path.join(OUT, stem + suf) for k, suf in
             (("npz", ".npz"), ("side", ".json"), ("log", ".log"),
              ("compat", "_compat.json"), ("v4", "_v4.json"))}
        missing = [k for k, v in p.items() if not os.path.isfile(v)]
        if missing:
            problems.append(f"{stem}: missing {missing}")
            continue
        side = json.load(open(p["side"]))
        comp = json.load(open(p["compat"]))
        v4 = json.load(open(p["v4"]))
        npz_sha = sha(p["npz"])
        comp_in = list(comp["inputs"].values())
        checks = {
            "npz_sha_eq_sidecar": npz_sha == side["npz_sha256"],
            "npz_sha_eq_compat_input": len(comp_in) == 1 and comp_in[0]["sha256"] == npz_sha,
            "ckpt_sha_eq_manifest": side["checkpoint_sha256"] == e["checkpoint_sha256"],
            "epoch_eq_manifest": side["epoch"] == e["stored_record"]["epoch"],
            "n_query_eq_manifest": side["n_query"] == e["stored_n_val"],
            "n_gallery_eq_manifest": side["n_gallery"] == e["stored_n_db"],
            "stored_eq_manifest": v4["values"]["stored"] == e["stored_mAP_at_R"],
            "v4_pass": v4["pass"] is True and all(v4["items"].values()),
            "no_unpinned_imports": v4["unpinned_imports"] == [],
            "wrapper_BIOG": side["wrapper"]["mode"] == "BIOG",
            "device_cpu": side["device"] == "cpu",
        }
        imp_bad = []
        for path, rec in side["imported_sources"].items():
            if path not in file_sha_cache:
                file_sha_cache[path] = sha(path) if os.path.isfile(path) else None
            if pins.get(path) != rec or file_sha_cache[path] != rec:
                imp_bad.append(path)
        checks["imports_pinned_and_current"] = not imp_bad
        log_txt = open(p["log"], errors="replace").read()
        checks["log_no_traceback"] = "Traceback" not in log_txt
        vals = v4["values"]
        d_sl = abs(vals["stored"] - vals["legacy_in_extraction"])
        d_lc = abs(vals["legacy_in_extraction"] - vals["sr_compat"])
        d_sc = abs(vals["stored"] - vals["sr_compat"])
        checks["diffs_within_tol"] = max(d_sl, d_lc, d_sc) <= TOL
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            problems.append(f"{stem}: {bad} {imp_bad[:3]}")
        rows.append({
            "entry": stem, "epoch": side["epoch"],
            "n_query": side["n_query"], "n_gallery": side["n_gallery"],
            "stored": vals["stored"], "legacy_in_extraction": vals["legacy_in_extraction"],
            "sr_compat": vals["sr_compat"],
            "abs_stored_legacy": d_sl, "abs_legacy_compat": d_lc, "abs_stored_compat": d_sc,
            "n_imported_sources": len(side["imported_sources"]),
            "npz_sha256": npz_sha, "checks": checks,
        })
    n_all_ok = sum(all(r["checks"].values()) for r in rows)
    summary = {
        "n_manifest_entries": len(man["entries"]), "n_rows": len(rows),
        "n_all_checks_ok": n_all_ok, "problems": problems, "tol": TOL,
        "manifest_sha256": sha(MANIFEST), "pins_sha256": sha(PINS),
        "tool_sha256": sha(os.path.abspath(__file__)),
        "max_abs_diff_any": max(max(r["abs_stored_legacy"], r["abs_legacy_compat"],
                                    r["abs_stored_compat"]) for r in rows) if rows else None,
        "n_distinct_imported_sources": len(file_sha_cache),
    }
    json.dump({"summary": summary, "rows": rows},
              open(os.path.join(HERE, "out", "V4_ATTEMPT2_TABLE.json"), "w"), indent=1,
              allow_nan=False)
    L = ["# SR attempt-2 V4 table (read-only tabulation)", "",
         f"entries {summary['n_rows']}/{summary['n_manifest_entries']}, all checks ok "
         f"{n_all_ok}/{len(rows)}, max |diff| {summary['max_abs_diff_any']!r}, tol {TOL}", "",
         "| entry | epoch | q/g | stored | extraction | compat | |s-e| | |e-c| | |s-c| | imports | checks |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['entry']} | {r['epoch']} | {r['n_query']}/{r['n_gallery']} | "
                 f"{r['stored']:.16f} | {r['legacy_in_extraction']:.16f} | {r['sr_compat']:.16f} | "
                 f"{r['abs_stored_legacy']:.1e} | {r['abs_legacy_compat']:.1e} | "
                 f"{r['abs_stored_compat']:.1e} | {r['n_imported_sources']} | "
                 f"{sum(r['checks'].values())}/{len(r['checks'])} |")
    L += ["", "problems: " + (json.dumps(problems) if problems else "none")]
    open(os.path.join(HERE, "out", "V4_ATTEMPT2_TABLE.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0 if (not problems and n_all_ok == len(rows) == len(man["entries"])) else 1


if __name__ == "__main__":
    sys.exit(main())
