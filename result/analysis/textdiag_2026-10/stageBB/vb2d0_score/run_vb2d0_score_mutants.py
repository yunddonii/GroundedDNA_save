"""(run 2: + D07-D17 after supervision 9947109a; run 1 kept in draft0_preserved/) Mutation battery for the new VB2D0 scoring code (2026-11-27): sr/vb2d0_sr_check.py, sr/vb2d0_sr_table.py, d3/vb2d0_d3.py. Each mutant
disables one whole condition in a COPY of its folder (the real folders are never modified); the file is READ first, the pattern count is
asserted, then written (the G1V16 run-1 defect); detected = a NAMED test fails; a collection error (id without '::') is BROKEN, not a
detection. Usage: run_vb2d0_score_mutants.py --scratch DIR --out mutants.json"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
F = "    if False:\n"
MUTANTS = [
    ("S01", "sr", "vb2d0_sr_check.py", "mideval gate value", '        gate["legacy_equal_mideval"] = v_leg is not None and abs(v_leg - ref["eval_mAP_at_R"]) <= TOL\n', '        gate["legacy_equal_mideval"] = True\n'),
    ("S02", "sr", "vb2d0_sr_check.py", "n_query from the entry", '        "n_query_as_entry": side.get("n_query") == e["n_query"],\n', '        "n_query_as_entry": True,\n'),
    ("S03", "sr", "vb2d0_sr_check.py", "n_gallery from the entry", '        "n_gallery_as_entry": side.get("n_gallery") == e["n_gallery"],\n', '        "n_gallery_as_entry": True,\n'),
    ("S04", "sr", "vb2d0_sr_check.py", "mideval file unchanged", '        if sha(ref["mideval"]) != ref["mideval_sha256"]:\n', '        if False:\n'),
    ("S05", "sr", "vb2d0_sr_check.py", "mideval pinned", '        if ref.get("kind") == "mideval_gate" and pins.get(ref.get("mideval")) != ref.get("mideval_sha256"):\n', '        if False:\n'),
    ("S06", "sr", "vb2d0_sr_check.py", "unknown kind fails verify", '        gate["known_reference_kind"] = False\n', '        pass\n'),
    ("S07", "sr", "vb2d0_sr_check.py", "run folders of 3 datasets", '        if any(f"+{d}_setting1_" in x for d in ("mscoco", "nuswide", "flickr25k")):\n', '        if "+mscoco_setting1_" in x:\n'),
    ("S08", "sr", "vb2d0_sr_table.py", "failed verify refused", '    if not res["verify"] or not all(v["pass"] for v in res["verify"].values()):\n', F),
    ("S09", "sr", "vb2d0_sr_table.py", "dataset field checked", '    if r.get("dataset") != ds:\n', F),
    ("S10", "sr", "vb2d0_sr_table.py", "population check", '    if not (r.get("population_check") or {}).get("same_rows_same_order"):\n', F),
    ("S11", "sr", "vb2d0_sr_table.py", "flickr provisional", 'PROVISIONAL = {"flickr"}\n', 'PROVISIONAL = set()\n'),
    ("S12", "sr", "vb2d0_sr_manifest.py", "mideval result_dir = entry epoch dir", '    if os.path.normpath(str(j.get("result_dir"))) != os.path.normpath(e["epoch_dir"]):\n', F),
    ("S13", "sr", "vb2d0_sr_manifest.py", "mideval epoch", '    if j.get("epoch") != e["epoch"]:\n', F),
    ("D01", "d3", "vb2d0_d3.py", "tool sha prefix", '    if not sha(path).startswith(prefix):\n', F),
    ("D02", "d3", "vb2d0_d3.py", "VB2D0 = VB2 expectations", '    D.ARM_EXPECT["VB2D0"] = dict(D.ARM_EXPECT["VB2"])\n', '    D.ARM_EXPECT["VB2D0"] = dict(D.ARM_EXPECT["VTB2"])\n'),
    ("D03", "d3", "vb2d0_d3.py", "label set = the 3 VB2 endpoints", '    if set(N) != VB2_ENDPOINT_LABELS:\n', F),
    ("D04", "d3", "vb2d0_d3.py", "checkpoint sha equal", '        if N[k]["ckpt_sha256"] != S[k]["ckpt_sha256"]:\n', '        if False:\n'),
    ("D05", "d3", "vb2d0_d3.py", "values within tolerance", '        if not (math.isfinite(a) and math.isfinite(b)) or abs(a - b) > REL_TOL * max(abs(a), abs(b), 1e-300):\n', '        if False:\n'),
    ("D06", "d3", "vb2d0_d3.py", "exactness reported", '        exact = exact and N[k]["parts"] == S[k]["parts"]\n', '        exact = True\n'),
    ("D07", "d3", "vb2d0_d3.py", "stored VB2 rows = the 3 endpoints only", '    S = {r["label"]: r for r in stored["rows"] if r["arm"] == "VB2" and r["label"] in VB2_ENDPOINT_LABELS}\n', '    S = {r["label"]: r for r in stored["rows"] if r["arm"] == "VB2"}\n'),
    ("D08", "d3", "vb2d0_d3.py", "completion: no duplicate", '    if len(keys) != len(set(keys)):\n', F),
    ("D09", "d3", "vb2d0_d3.py", "completion: exactly the 9 keys", '    if set(keys) != EXPECTED_KEYS:\n', F),
    ("D10", "d3", "vb2d0_d3.py", "completion: FZ control", '    if fz.get("all_exactly_zero") is not True or sorted(fz.get("rows") or []) != sorted(f"FZ/{d}/e{e:03d}" for d, e in ENDPOINTS.items()):\n', F),
    ("D11", "d3", "vb2d0_d3.py", "completion: reproduction passed", '    if repro_probs:\n', F),
    ("D12", "d3", "vb2d0_d3.py", "completion: VB2D0 rows finite", '    if len(v) != 3 or not all(r.get("parts", {}).get("vision", {}).get("aggregates") and _all_finite(r["parts"]) for r in v):\n', F),
    ("D13", "d3", "vb2d0_d3_manifest.py", "manifest: endpoint only", '        for e in [stop]:                       # the fixed endpoint only (pre-note 144c1653): no other epoch is read\n', '        for e in eps:\n'),
    ("D14", "d3", "vb2d0_d3_manifest.py", "manifest: exactly the 9 keys", '    if len(keys) != len(set(keys)) or set(keys) != EXPECTED_KEYS:\n', F),
    ("D15", "d3", "vb2d0_d3_manifest.py", "manifest: bytes = record", '            if sha(os.path.join(d, "model_state_dict.pth")) != rt["checkpoint_sha256"]:\n', '            if False:\n'),
    ("D16", "d3", "make_vb2d0_d3_pins.sh", "pins: producer failure stops", '  rm -f $RF; echo "row producer failed: no PIN written"; exit 1\n', '  rm -f $RF; echo "row producer failed: no PIN written"\n'),
    ("D18", "d3", "vb2d0_d3.py", "completion: VB2D0 wd 0.0 / VB2 wd 0.06", '        if len(rows_a) != 3 or bad:\n', F),
    ("D19", "d3", "vb2d0_d3.py", "wd parsed as a finite float", '    return math.isfinite(x) and x == want\n', '    return x == want or x != x\n'),
    ("D17", "d3", "make_vb2d0_d3_pins.sh", "pins: exactly 27 row paths", '[ "${#ROWS[@]}" -eq 27 ] || { echo "row list has ${#ROWS[@]} paths, expected 27: no PIN written"; exit 1; }\n', ''),
]


def run_copy(scratch, name, folder, mutate):
    d = os.path.join(scratch, name)
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(os.path.join(HERE, folder), d, ignore=shutil.ignore_patterns("__pycache__", "out", "out_d3", "mutants*.json"))
    if mutate:
        f, old, new = mutate
        p = os.path.join(d, f)
        src = open(p).read()
        assert src.count(old) == 1, (name, src.count(old))
        open(p, "w").write(src.replace(old, new))
    bt = os.path.join(scratch, name + "_bt")
    p = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={bt}", "tests/"], cwd=d, capture_output=True,
                       text=True, timeout=900, env={**{k: v for k, v in os.environ.items() if k != "PYTHONPATH"}, "CUDA_VISIBLE_DEVICES": ""})
    failed = sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+)", p.stdout, re.M)))
    last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    shutil.rmtree(d, ignore_errors=True); shutil.rmtree(bt, ignore_errors=True)
    return p.returncode, failed, last


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--scratch", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing"); return 2
    os.makedirs(a.scratch, exist_ok=True)
    res = {"baselines": {}, "mutants": []}
    for folder in ("sr", "d3"):
        rc, _, last = run_copy(a.scratch, f"baseline_{folder}", folder, None)
        res["baselines"][folder] = {"rc": rc, "last": last}
        if rc != 0:
            json.dump(res, open(a.out, "x"), indent=1); print("[score-mut] baseline failed:", folder, last); return 2
    for mid, folder, f, what, old, new in MUTANTS:
        n = open(os.path.join(HERE, folder, f)).read().count(old)
        if n != 1:
            res["mutants"].append({"id": mid, "what": what, "status": f"NOT APPLIED (pattern count {n})"}); print(f"[score-mut] {mid} pattern count {n}"); continue
        rc, failed, last = run_copy(a.scratch, mid, folder, (f, old, new))
        broken = any("::" not in t for t in failed)
        det = rc != 0 and bool(failed) and not broken
        res["mutants"].append({"id": mid, "file": f"{folder}/{f}", "what": what, "detected": det, "broken": broken, "rc": rc, "failed_tests": failed, "last": last})
        print(f"[score-mut] {mid} {what}: {'DETECTED' if det else ('BROKEN' if broken else 'MISSED')} ({last})", flush=True)
    app = [m for m in res["mutants"] if "detected" in m]
    res["summary"] = {"applied": len(app), "detected": sum(m["detected"] for m in app), "missed": [m["id"] for m in app if not m["detected"]],
                      "broken": [m["id"] for m in app if m["broken"]], "not_applied": [m["id"] for m in res["mutants"] if "detected" not in m]}
    json.dump(res, open(a.out, "x"), indent=1); print("[score-mut] summary", res["summary"]); return 0


if __name__ == "__main__":
    sys.exit(main())
