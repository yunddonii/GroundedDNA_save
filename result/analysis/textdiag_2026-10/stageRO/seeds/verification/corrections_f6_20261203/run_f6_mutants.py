"""(f6, 2026-12-03) Must-fail check of the f6 corrections. Each mutant is ONE text substitution (the old text must occur exactly once) on a
fresh scratch copy of the NAMED files; nothing in the package is modified.
  C-* (seed_completion.check): the problem-recording helper drops ONE code entirely, so that whole refusal condition is disabled at every
       site where it is raised.  V-* (seed_completion.verify): the same for one verify code.
  L1 lane runner INELIGIBLE back to rc 0; L2 lslocks failure back to "no lease"; L3 plan never stored; L4 existing-plan refusal removed;
  R1 the runner's entry verify command replaced by `true` (line and marker kept); P1 the PIN builder's completion gate bypassed; S1 the summary rule back to
  UNDESIGNATED.
C / V / R1 run the WHOLE tests/test_seed_completion.py (every failing test is recorded); the others run their declared nodes only (those
files' other tests read package-relative real files a scratch copy does not hold). Detected = pytest rc 1, every declared node FAILED, no
collection error. Positive controls (unmutated copies: the whole completion file and every declared node) must pass first.
Usage: run_f6_mutants.py SCRATCH OUT.json   (refuses to overwrite; runs one pytest at a time)"""
import json
import os
import re
import shutil
import subprocess
import sys
import time

RO = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO"
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
FILES = {"seeds": ["seed_completion.py", "launch_seed_lanes.sh", "run_ro_seed_lane.sh", "tests/completion_fixture.py",
                   "tests/test_seed_completion.py", "tests/test_seed_training.py"],
         "score_seeds": ["make_roscore_seed_pins.py", "run_roscore_seeds.sh", "ro_seed_summary.py", "ro_seed_check.py", "ro_seed_table.py",
                         "ro_seed_verdict.py", "ro_seed_manifest.py", "RO_SEED_MANIFEST_TEMPLATE.json", "tests/test_roscore_seeds.py"]}
TC = "seeds/tests/test_seed_completion.py"
TT = "seeds/tests/test_seed_training.py"
TS = "score_seeds/tests/test_roscore_seeds.py"
ADD_C = "        probs.append([code, detail])\n"
ADD_V = "        bad.append([code, detail])\n"


def cmut(code):
    return ADD_C, f"        probs.append([code, detail]) if code != {code!r} else None\n"


def vmut(code):
    return ADD_V, f"        bad.append([code, detail]) if code != {code!r} else None\n"


C = {"plan": ["test_plan_problem_refused[exec_sha]", "test_plan_problem_refused[no_plan]", "test_plan_problem_refused[k0]"],
     "missing_cell": ["test_missing_cell_refused[status]", "test_missing_cell_refused[plan]"],
     "duplicate_cell": ["test_duplicate_cell_refused[status]", "test_duplicate_cell_refused[plan]"],
     "extra_cell": ["test_extra_cell_refused[status]", "test_extra_cell_refused[plan]"],
     "extra_record": ["test_extra_record_refused[lane_status]", "test_extra_record_refused[tmux_record]"],
     "nonzero_rc": ["test_nonzero_rc_refused", "test_not_established_record_kept_partial_artifacts_kept"],
     "exec_start": ["test_exec_start_failed_refused"],
     "ineligible": ["test_ineligible_end_manifest_refused[mismatch_logged]", "test_ineligible_end_manifest_refused[end_check_missing]"],
     "not_terminal": [f"test_not_terminal_refused[{x}]" for x in ("wrapper_rc124", "wrapper_status_missing", "lane_status_missing", "no_lane_done")],
     "launch_mismatch": ["test_launch_mismatch_refused[gpu]", "test_launch_mismatch_refused[tmux_cmd]"],
     "sequence": ["test_sequence_refused_alone[reordered]", "test_sequence_refused_alone[unstamped_line]"]}
V = {"record": ["test_record_missing_or_other_checker_refused"],
     "record_pin": ["test_record_edited_after_pin_refused"],
     "record_status": ["test_not_established_record_kept_partial_artifacts_kept"],
     "checker_changed": ["test_record_missing_or_other_checker_refused"],
     "evidence_changed": [f"test_evidence_edited_after_record_refused[{x}]" for x in ("lane_status_timestamp", "plan_whitespace",
                                                                                     "wrapper_status", "wrapper_cmd")]
                         + ["test_runner_entry_refuses_changed_completion[lane_status_edited]",
                            "test_runner_entry_refuses_changed_completion[plan_edited]"],
     "recheck": ["test_forged_complete_record_refused_by_recheck"]}
MUT = [(f"C-{k}", "seeds/seed_completion.py", *cmut(k), TC, True, v) for k, v in C.items()] \
    + [(f"V-{k}", "seeds/seed_completion.py", *vmut(k), TC, True, v) for k, v in V.items()] + [
    ("L1", "seeds/run_ro_seed_lane.sh", '{ log "lane_results=INELIGIBLE"; lane_rc=8; }', 'log "lane_results=INELIGIBLE"', TT, False,
     ["test_lane_runner_ineligible_exits_nonzero_and_keeps_record[False]"]),
    ("L2", "seeds/launch_seed_lanes.sh",
     '|| { echo "[seed-launch] lslocks failed (rc $?): GPU leases cannot be read; nothing started"; exit 5; }', '|| LQ=""', TT, False,
     [f"test_launcher_lslocks_failure_exit5_nothing_started[{d}-{h}]" for d in ("False", "True") for h in ("rc1", "missing_binary")]),
    ("L3", "seeds/launch_seed_lanes.sh", 'if [ "$MODE" != "--dry-run" ]; then   # store the plan', 'if false; then   # store the plan', TT, False,
     ["test_launcher_stores_plan_before_any_launch"]),
    ("L4", "seeds/launch_seed_lanes.sh", '[ -e "$PLANF" ] && { echo "[seed-launch] a stored launch plan exists: $PLANF"; exit 4; }\n', "", TT,
     False, ["test_launcher_refuses_existing_plan_and_dry_run_stores_none"]),
    ("R1", "score_seeds/run_roscore_seeds.sh", '"$PY" -I "$SC" verify', 'true "$SC" verify', TC, True,
     [f"test_runner_entry_refuses_changed_completion[{x}]" for x in ("lane_status_edited", "plan_edited", "record_not_established")]),
    ("P1", "score_seeds/make_roscore_seed_pins.py", "    bad = SC.verify(rec_p, seeds_dir)\n", "    bad = []\n", TS, False,
     ["test_pins_completion_gate_and_section[evidence_edited]", "test_pins_completion_gate_and_section[lane_failed]"]),
    ("S1", "score_seeds/ro_seed_summary.py", 'BINDING_SUMMARY = "3of3"', 'BINDING_SUMMARY = "UNDESIGNATED"', TS, False,
     ["test_summary_binding_rule_is_3of3", "test_summary_rules"]),
]


def copy(dst):
    for pkg, fs in FILES.items():
        for f in fs:
            os.makedirs(os.path.dirname(os.path.join(dst, pkg, f)), exist_ok=True)
            shutil.copy2(os.path.join(RO, pkg, f), os.path.join(dst, pkg, f))


def run(d, tf, nodes, whole, bt):
    env = {**os.environ, "GDNA_NUM_SEMANTIC_PARTS": "5", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    args = [tf] if whole else [f"{tf}::{n}" for n in nodes]
    r = subprocess.run([PY, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-rA", "-q", "--basetemp", bt] + args,
                       cwd=d, env=env, capture_output=True, text=True, timeout=1200)
    shutil.rmtree(bt, ignore_errors=True)
    failed = set(re.findall(r"^FAILED \S+?::(.+?)(?: - .*)?$", r.stdout, re.M))
    passed = set(re.findall(r"^PASSED \S+?::(.+?)\s*$", r.stdout, re.M))
    ce = bool(re.search(r"^ERROR ", r.stdout, re.M)) or r.returncode in (2, 3, 4, 5)
    return r.returncode, failed, passed, ce, r.stdout[-1500:]


def main():
    sd, out = sys.argv[1], sys.argv[2]
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    os.makedirs(sd, exist_ok=True)
    t0 = time.time()
    rec = {"written_by": os.path.abspath(__file__), "mutants": [], "positive_control": {}}
    d = os.path.join(sd, "pc")
    copy(d)
    rc, failed, passed, ce, tail = run(d, TC, [], True, os.path.join(sd, "bt_pc_c"))
    rec["positive_control"]["test_seed_completion.py (whole)"] = {"rc": rc, "n_passed": len(passed), "n_failed": len(failed), "ok": rc == 0 and not failed}
    for tf in (TT, TS):
        nodes = sorted({n for m in MUT if m[4] == tf for n in m[6]})
        rc, failed, passed, ce, tail = run(d, tf, nodes, False, os.path.join(sd, "bt_pc_" + os.path.basename(tf)))
        rec["positive_control"][f"{os.path.basename(tf)} (declared nodes)"] = {"rc": rc, "n": len(nodes), "ok": rc == 0 and passed == set(nodes)}
    shutil.rmtree(d, ignore_errors=True)
    print(f"positive controls {rec['positive_control']}", flush=True)
    for mid, f, old, new, tf, whole, nodes in MUT:
        d = os.path.join(sd, mid)
        copy(d)
        src = open(os.path.join(d, f)).read()
        m = {"id": mid, "file": f, "old": old.strip(), "new": new.strip(), "test_file": tf, "run": "whole file" if whole else "declared nodes",
             "declared": nodes, "occurrences": src.count(old)}
        if m["occurrences"] != 1:
            m.update(detected=False)
        else:
            mutated = src.replace(old, new)
            with open(os.path.join(d, f), "w") as fh:
                fh.write(mutated)
            rc, failed, passed, ce, tail = run(d, tf, nodes, whole, os.path.join(sd, f"bt_{mid}"))
            m.update(rc=rc, failed=sorted(failed), n_passed=len(passed), collection_error=ce,
                     detected=bool(rc == 1 and set(nodes) <= failed and not ce))
            if not m["detected"]:
                m["tail"] = tail
        shutil.rmtree(d, ignore_errors=True)
        rec["mutants"].append(m)
        print(f"{mid} {f}: detected={m['detected']} rc={m.get('rc')} failed={len(m.get('failed', []))}", flush=True)
    rec["n_mutants"] = len(MUT)
    rec["n_detected"] = sum(m["detected"] for m in rec["mutants"])
    rec["pass"] = all(v["ok"] for v in rec["positive_control"].values()) and rec["n_detected"] == len(MUT)
    rec["seconds"] = round(time.time() - t0, 1)
    with open(out, "x") as fh:
        json.dump(rec, fh, indent=1)
    print(f"detected {rec['n_detected']}/{len(MUT)}; PASS={rec['pass']} ({rec['seconds']} s)")
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
