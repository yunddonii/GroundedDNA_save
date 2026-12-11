"""(2026-12-03, RO score package verification) Small must-fail mutant battery on the NEW wiring only. Each mutant removes a whole condition
(the replaced text must occur exactly once). For every mutant: a fresh scratch copy of the NAMED package files (never the shared tree;
basetemp outside the copy; a free-space guard), the mutation applied to the copy, then pytest on the copy's tests with the node ids
declared BEFORE the run. Detected = pytest rc 1, every declared node reported FAILED, and no collection error ("ERROR" line or rc 2 /
4 / 5). A positive control (the unmutated copy, the union of all declared nodes) must pass (rc 0) first.
Run 1 (14/15) is kept as MUTANTS_ROSCORE_20261203_run1_parsebug.json: the battery parsed node ids up to the first space, so
M11's declared node (an id with a space) was never matched although the test failed (rc 1); fixed here (ids without spaces, parser
reads to " - ").
Usage: run_roscore_mutants.py SCRATCH_DIR OUT.json   (refuses to overwrite; deletes its scratch copies and basetemps afterwards)"""
import json
import os
import re
import shutil
import subprocess
import sys
import time

PKG = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/score"
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
FILES = ["ro_primary.py", "ro_check.py", "ro_table.py", "ro_verdict.py", "ro_manifest.py", "ro_mech.py", "t2_near.py", "run_roscore.sh",
         "ro_manifest.json", "tests/test_roscore.py"]
T = "tests/test_roscore.py::"
MUTANTS = [
    ("M01", "ro_primary.py", "    return S < med\n", "    return np.ones_like(S, dtype=bool)\n",
     ["test_primary_coco_count_matches_recount[0]", "test_primary_end_to_end_coco"]),
    ("M02", "ro_primary.py", "    return ql.any(1)[:, None] & gl.any(1)[None, :] & ~share\n", "    return ~share\n",
     ["test_primary_label_count_matches_recount[0]"]),
    ("M03", "ro_primary.py", 'return bool(b.get("n", 0) > 0 and b.get("hi") is not None and b["hi"] < 0)', 'return bool(b.get("n", 0) > 0)',
     ["test_primary_met_rule"]),
    ("M04", "ro_table.py", '            elif v["met"] is not True:\n', '            elif v["met"] is False:\n', ["test_na_is_not_a_pass"]),
    ("M05", "ro_table.py", '        if s.get("met") is not True:\n            failed.append("s10")\n', '        if False:\n            failed.append("s10")\n',
     ["test_s10_guard_coco_only_and_flickr_readings"]),
    ("M06", "ro_table.py", '            if reading == "R2" and ds in PROVISIONAL_SR:\n', '            if False:\n',
     ["test_s10_guard_coco_only_and_flickr_readings"]),
    ("M07", "ro_verdict.py", "NEED = 2\n", "NEED = 0\n", ["test_verdict_two_of_three"]),
    ("M08", "ro_check.py", "        if any(fx.get(k) is not None for k in NEW_KEYS):\n", "        if False:\n",
     ["test_base_entry_must_expect_new_keys_absent"]),
    ("M09", "ro_check.py", '            if got["added"] != added:\n', "            if False:\n", ["test_args_diff_negative_cases"]),
    ("M10", "ro_check.py", '        gate["stored_arrays_equal"] = ok\n', '        gate["stored_arrays_equal"] = True\n', ["test_base_gate"]),
    ("M11", "run_roscore.sh",
     '    if [ "$at" = "BASE" ]; then echo "[roscore] BASE REPRODUCTION CONTROL FAILED at verify ($name): $base NOT ESTABLISHED"; return 30; fi\n', "",
     ["test_runner_base_gate_failure_stops_with_30[base_verify_30]"]),
    ("M12", "run_roscore.sh", '  if [ "$f" -eq 0 ]; then\n', "  if true; then\n", ["test_runner_failed_stream_gives_no_verdict_for_its_base"]),
    ("M13", "ro_mech.py", "    same = (target.argmax(dim=-1) == student.argmax(dim=-1)) & valid\n",
     "    same = (target.argmax(dim=-1) == student.argmax(dim=-1))\n", ["test_mech_agreement_kl_and_cos"]),
    ("M14", "ro_check.py", '            if bases.get((e.get("dataset"), e.get("epoch"), e.get("base"))) != ref.get("own_base"):\n',
     "            if False:\n", ["test_static_refuses_wrong_own_base"]),
    ("M15", "ro_table.py", '    if near.get("pass") is not True or near.get("t2") != an or near.get("base") != bn:\n', "    if False:\n",
     ["test_table_refuses_mismatched_records"]),
]


def copy_pkg(dst):
    for f in FILES:
        os.makedirs(os.path.dirname(os.path.join(dst, f)), exist_ok=True)
        shutil.copy2(os.path.join(PKG, f), os.path.join(dst, f))


def run_nodes(pkg, nodes, bt):
    env = {**os.environ, "GDNA_NUM_SEMANTIC_PARTS": "5", "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "8"}
    env.pop("PYTHONPATH", None)
    cmd = [PY, "-m", "pytest", "-p", "no:cacheprovider", "-rA", "-q", "--basetemp", bt] + [T + n for n in nodes]
    r = subprocess.run(cmd, cwd=pkg, env=env, capture_output=True, text=True, timeout=900)
    shutil.rmtree(bt, ignore_errors=True)
    failed = set(re.findall(r"^FAILED tests/test_roscore\.py::(.+?)(?: - .*)?$", r.stdout, re.M))      # node ids may hold spaces
    passed = set(re.findall(r"^PASSED tests/test_roscore\.py::(.+?)\s*$", r.stdout, re.M))
    coll_err = bool(re.search(r"^ERROR ", r.stdout, re.M)) or r.returncode in (2, 3, 4, 5)
    return r.returncode, failed, passed, coll_err, r.stdout[-1500:]


def main():
    sd, out = sys.argv[1], sys.argv[2]
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    if shutil.disk_usage(sd if os.path.isdir(sd) else os.path.dirname(sd)).free < 5 * 2 ** 30:
        sys.exit("less than 5 GiB free; refusing")
    os.makedirs(sd, exist_ok=True)
    t0 = time.time()
    rec = {"files": FILES, "mutants": [], "started": time.strftime("%F %T %Z")}
    allnodes = sorted({n for m in MUTANTS for n in m[4]})
    pc = os.path.join(sd, "pc", "pkg")
    copy_pkg(pc)
    rc, failed, passed, ce, tail = run_nodes(pc, allnodes, os.path.join(sd, "bt_pc"))
    rec["positive_control"] = {"rc": rc, "n_passed": len(passed), "n_nodes": len(allnodes), "ok": rc == 0 and passed == set(allnodes)}
    shutil.rmtree(os.path.join(sd, "pc"), ignore_errors=True)
    print(f"positive control rc={rc} passed {len(passed)}/{len(allnodes)}", flush=True)
    if not rec["positive_control"]["ok"]:
        rec["positive_control"]["tail"] = tail
    for mid, f, old, new, nodes in MUTANTS:
        d = os.path.join(sd, mid, "pkg")
        copy_pkg(d)
        p = os.path.join(d, f)
        src = open(p).read()
        n = src.count(old)
        m = {"id": mid, "file": f, "declared": nodes, "occurrences": n}
        if n != 1:
            m.update(detected=False, why="mutation text not found exactly once")
        else:
            with open(p, "w") as fh:
                fh.write(src.replace(old, new))
            rc, failed, passed, ce, tail = run_nodes(d, nodes, os.path.join(sd, f"bt_{mid}"))
            m.update(rc=rc, failed=sorted(failed), collection_error=ce, detected=bool(rc == 1 and set(nodes) <= failed and not ce))
            if not m["detected"]:
                m["tail"] = tail
        shutil.rmtree(os.path.join(sd, mid), ignore_errors=True)
        rec["mutants"].append(m)
        print(f"{mid} {f}: detected={m['detected']} rc={m.get('rc')} failed={m.get('failed')}", flush=True)
    rec["n_detected"] = sum(m["detected"] for m in rec["mutants"])
    rec["n_mutants"] = len(MUTANTS)
    rec["seconds"] = round(time.time() - t0, 1)
    rec["pass"] = rec["positive_control"]["ok"] and rec["n_detected"] == rec["n_mutants"]
    with open(out, "x") as fh:
        json.dump(rec, fh, indent=1)
    print(f"PASS={rec['pass']} detected {rec['n_detected']}/{rec['n_mutants']} in {rec['seconds']} s")
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
