"""(2026-12-03, CPD + RO seed packages) small must-fail mutant check on the NEW seed wiring only (seed-matched own base, seed list check,
seed verdict / summary checks, launcher idle and arm-dir refusals). Each mutant removes a whole condition (text must occur once), on a
fresh scratch copy of the NAMED files; detected = pytest rc 1, every declared node FAILED, no collection error. A positive control (the
unmutated copies, all declared nodes) must pass first.  Usage: run_seed_mutants.py SCRATCH OUT.json   (refuses to overwrite)"""
import json
import os
import re
import shutil
import subprocess
import sys
import time

RO = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO"
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
PKGS = {"score": (os.path.join(RO, "score_seeds"), ["ro_seed_check.py", "ro_seed_table.py", "ro_seed_verdict.py", "ro_seed_summary.py",
                                                     "ro_seed_manifest.py", "make_roscore_seed_pins.py", "run_roscore_seeds.sh",
                                                     "RO_SEED_MANIFEST_TEMPLATE.json", "tests/test_roscore_seeds.py"], "tests/test_roscore_seeds.py"),
        "train": (os.path.join(RO, "seeds"), ["launch_seed_lanes.sh", "tests/test_seed_training.py"], "tests/test_seed_training.py")}
MUT = [
    ("S1", "score", "ro_seed_check.py", '            if bases.get((e.get("dataset"), e.get("seed"), e.get("epoch"), e.get("base"))) != ref.get("own_base"):\n',
     "            if False:\n", ["test_static_own_base_is_seed_matched"]),
    ("S2", "score", "run_roscore_seeds.sh",
     '  [ "$gota" = "$wanta" ] || { echo "[roscore] list check: $ds $base s$seed ARMS rows are not exactly the 2 expected (RO at P, L); nothing extracted"; return 2; }\n',
     "", ["test_seed_stream_bad_list_zero_calls[other_seed_rows]"]),
    ("S3", "score", "ro_seed_summary.py", '{"n_seeds_candidate": n, "met": n >= need}', '{"n_seeds_candidate": n, "met": True}', ["test_summary_rules"]),
    ("S4", "score", "ro_seed_summary.py", "    if (v.get(\"seed\") if seed != 42 else v.get(\"seed\", 42)) != seed:\n", "    if False:\n",
     ["test_summary_refuses_wrong_inputs"]),
    ("S5", "score", "ro_seed_verdict.py", ' or t.get("seed") != seed:', ":", ["test_verdict_refuses_another_seeds_table"]),
    ("S6", "score", "run_roscore_seeds.sh", 'if [ "$nver" -eq 2 ]; then', "if true; then", ["test_runner_failed_seed_stream_no_verdict_no_summary"]),
    ("T1", "train", "launch_seed_lanes.sh", "    if u in apps or mem > 100 or lease in locks:\n", "    if False:\n",
     ["test_launcher_refuses[busy-5]", "test_launcher_refuses[lease-5]"]),
    ("T2", "train", "launch_seed_lanes.sh",
     'for x in "$RESULT"/*CPDXBRO_N59_s43+* "$RESULT"/*CPDXBRO_N59_s44+*; do [ -e "$x" ] && { echo "[seed-launch] an arm run directory exists: $x"; exit 4; }; done\n',
     "", ["test_launcher_refuses[armdir-4]"]),
]


def copy(pkg, dst):
    src, files, _ = PKGS[pkg]
    for f in files:
        os.makedirs(os.path.dirname(os.path.join(dst, f)), exist_ok=True)
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))


def run(pkg, d, nodes, bt):
    env = {**os.environ, "GDNA_NUM_SEMANTIC_PARTS": "5", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    tf = PKGS[pkg][2]
    r = subprocess.run([PY, "-m", "pytest", "-p", "no:cacheprovider", "-rA", "-q", "--basetemp", bt] + [f"{tf}::{n}" for n in nodes],
                       cwd=d, env=env, capture_output=True, text=True, timeout=900)
    shutil.rmtree(bt, ignore_errors=True)
    failed = set(re.findall(r"^FAILED \S+?::(.+?)(?: - .*)?$", r.stdout, re.M))
    passed = set(re.findall(r"^PASSED \S+?::(.+?)\s*$", r.stdout, re.M))
    return r.returncode, failed, passed, bool(re.search(r"^ERROR ", r.stdout, re.M)) or r.returncode in (2, 3, 4, 5), r.stdout[-1200:]


def main():
    sd, out = sys.argv[1], sys.argv[2]
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    os.makedirs(sd, exist_ok=True)
    t0 = time.time()
    rec = {"mutants": [], "positive_control": {}}
    for pkg in PKGS:
        nodes = sorted({n for m in MUT if m[1] == pkg for n in m[5]})
        d = os.path.join(sd, f"pc_{pkg}")
        copy(pkg, d)
        rc, failed, passed, ce, tail = run(pkg, d, nodes, os.path.join(sd, f"bt_pc_{pkg}"))
        rec["positive_control"][pkg] = {"rc": rc, "ok": rc == 0 and passed == set(nodes), "n": len(nodes)}
        shutil.rmtree(d, ignore_errors=True)
    for mid, pkg, f, old, new, nodes in MUT:
        d = os.path.join(sd, mid)
        copy(pkg, d)
        src = open(os.path.join(d, f)).read()
        m = {"id": mid, "file": f, "declared": nodes, "occurrences": src.count(old)}
        if m["occurrences"] != 1:
            m.update(detected=False)
        else:
            open(os.path.join(d, f), "w").write(src.replace(old, new))
            rc, failed, passed, ce, tail = run(pkg, d, nodes, os.path.join(sd, f"bt_{mid}"))
            m.update(rc=rc, failed=sorted(failed), collection_error=ce, detected=bool(rc == 1 and set(nodes) <= failed and not ce))
            if not m["detected"]:
                m["tail"] = tail
        shutil.rmtree(d, ignore_errors=True)
        rec["mutants"].append(m)
        print(f"{mid} {f}: detected={m['detected']} rc={m.get('rc')}", flush=True)
    rec["n_detected"] = sum(m["detected"] for m in rec["mutants"])
    rec["pass"] = all(v["ok"] for v in rec["positive_control"].values()) and rec["n_detected"] == len(MUT)
    rec["seconds"] = round(time.time() - t0, 1)
    with open(out, "x") as fh:
        json.dump(rec, fh, indent=1)
    print(f"positive controls {rec['positive_control']}; detected {rec['n_detected']}/{len(MUT)}; PASS={rec['pass']} ({rec['seconds']} s)")
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
