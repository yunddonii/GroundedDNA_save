"""(2026-11-29, T2CT CUR-B 9 + G-nest v2) mutation battery for tests/test_t2ct_curb.py. Each mutant disables one WHOLE condition of
run_t2ct_curb.sh or check_t2ct_gnest.py in a COPY of stageT2CT (never the real directory). DETECTED = pytest rc != 0 with at least one
'N failed' in the last line and no 'error' (a collection error is not a detection). The basetemp lies OUTSIDE the copy and is removed
after every run; free space must be >= 40 GiB to start and >= 30 GiB before every run. Records the sha256 of the tested files.
Usage: run_curb_mutants.py WORKDIR OUT_JSON"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
WORK, OUT = sys.argv[1], sys.argv[2]
RUN, CHK = "run_t2ct_curb.sh", "check_t2ct_gnest.py"
KR = "runner or path"                                   # runner mutants: the runner / path-check tests
KA = ""                                                 # checker mutants: the whole file
M = [
    # ---------------- runner
    ("out-exists check removed", RUN, '[ ! -e $OUT ] || { echo "[t2ct-curb] $OUT exists; runs once"; exit 4; }\n', "", KR),
    ("PIN check before the run removed", RUN, "pins || exit 3\n", "", KR),
    ("construction check removed", RUN,
     '( cd $T && timeout --kill-after=30 600 env GDNA_NUM_SEMANTIC_PARTS=5 $PY -I gen_t2ct.py --check > /dev/null ) || { echo "[t2ct-curb] construction check failed"; exit 5; }\n', "", KR),
    ("GATE1_OK bytes check removed", RUN,
     '[ "$(filesha $G1OK)" = "$G1OK_SHA" ] || { echo "[t2ct-curb] GATE1_OK.json is not the recorded file"; exit 8; }\n', "", KR),
    ("GATE1_OK content check removed", RUN,
     "timeout --kill-after=10 120 $PY -I -c \"import json,sys; d=json.load(open(sys.argv[1])); assert d['pass'] is True and d['start_pins_sha256'] == d['pins_sha256'] == sys.argv[2]\" $G1OK $G1PIN \\\n"
     '  || { echo "[t2ct-curb] GATE1_OK.json does not record a passed gate 1 with the gate-1 PIN"; exit 8; }\n', "", KR),
    ("gate-1 status check removed", RUN,
     "[ \"$(filesha $G1ST)\" = \"$G1ST_SHA\" ] && grep -qx 'rc=0' $G1ST || { echo \"[t2ct-curb] the gate-1 tmux status is not the recorded rc=0 file\"; exit 8; }\n", "", KR),
    ("POST_APPLY bytes check removed", RUN,
     '[ "$(filesha $APPLIED)" = "$APPLIED_SHA" ] || { echo "[t2ct-curb] POST_APPLY record is not the recorded file"; exit 8; }\n', "", KR),
    ("applied-tree check removed", RUN,
     '( cd $APPLIED_TREE && timeout --kill-after=10 120 sha256sum -c --quiet $APPLIED ) || { echo "[t2ct-curb] the shared tree is not the applied source"; exit 8; }\n', "", KR),
    ("G-nest preflight rc ignored", RUN,
     '  > $OUT/gnest_preflight.log 2>&1 || { echo "[t2ct-curb] G-nest preflight FAILED (a reference is missing or changed): zero cells started"; exit 9; }\n',
     "  > $OUT/gnest_preflight.log 2>&1\n", KR),
    ("path-check rc ignored", RUN,
     ' || { echo "[t2ct-curb] a command path resolves into /data, or the tags differ from the manifest (or the check failed)"; exit 5; }\n', "\n", KR),
    ("path check: /data condition off", RUN, "            bad.append((t, tok, os.path.realpath(tok)))\n", "            pass\n", KR),
    ("path check: manifest-tag condition off", RUN, "assert mt == sorted(tags), (mt, sorted(tags))\n", "pass\n", KR),
    ("run-dir absence check removed", RUN, 'nodir "${TAGS[@]}" || exit 4\n', "", KR),
    ("disk floor removed", RUN, "floor || exit 6\n", "", KR),
    ("disk floor lowered to 20000 MiB", RUN, "FLOOR_MIB=38432\n", "FLOOR_MIB=20000\n", KR),
    ("df status ignored", RUN, '  [ "$dfrc" -eq 0 ] || { echo "[t2ct-curb] df failed (rc $dfrc)"; return 1; }\n', "", KR),
    ("GPU validity check removed", RUN, 'gpuvalid "${G[@]}"; v=$?; [ $v -eq 0 ] || exit $v\n', "", KR),
    ("GPU idle check removed", RUN, 'gpufree "${G[@]}" || exit 7\n', "", KR),
    ("cell rc ignored", RUN,
     '[ $crc -eq 0 ] && [ "$n0" -eq 9 ] && [ "$(wc -l < $OUT/cells.txt)" -eq 9 ] || {\n'
     '  echo "[t2ct-curb] at least one cell failed (rc 0: $n0 of 9): $(tr \'\\n\' \' \' < $OUT/cells.txt); not started: $(tr \'\\n\' \' \' < $OUT/not_started.txt); no gate read"; exit 10; }\n', "", KR),
    ("queue continues after a failed cell", RUN,
     '    cell "$g" "$u" "${x%%:*}" "${x##*:}" || { local y skip=0; for y in "$@"; do [ $skip -eq 1 ] && echo "${y%%:*}" >> $OUT/not_started.txt\n'
     '        [ "$y" = "$x" ] && skip=1; done; return 1; }; done; return 0; }\n',
     '    cell "$g" "$u" "${x%%:*}" "${x##*:}" || true; done; return 0; }\n', KR),
    ("NUS and Flickr run in parallel on one GPU", RUN,
     'for i in 3 4 5; do ( queue ${G[$i]} ${U[$i]} "${TAGS[$i]}:$TMO_NUS" "${TAGS[$((i + 3))]}:$TMO_FLICKR" ) & pids+=($!); done\n',
     'for i in 3 4 5; do ( queue ${G[$i]} ${U[$i]} "${TAGS[$i]}:$TMO_NUS" ) & pids+=($!); ( queue ${G[$i]} ${U[$i]} "${TAGS[$((i + 3))]}:$TMO_FLICKR" ) & pids+=($!); done\n', KR),
    ("G-nest gate rc ignored", RUN,
     '[ $grc -eq 0 ] || { echo "[t2ct-curb] G-nest gate FAILED (rc $grc): see $OUT/gnest_gate.json for the entries NOT ESTABLISHED"\n'
     "  size_ok_all; pins; exit 15; }\n", "", KR),
    ("size caps removed", RUN, "size_ok_all || exit 13\n", "", KR),
    ("start-PIN identity check removed", RUN,
     '[ "$(sha256sum $PINS | cut -c1-64)" = "$START_PIN_SHA" ] && cmp -s $PINS $OUT/PINS_at_start.txt || { echo "[t2ct-curb] the PIN file changed during the run"; exit 12; }\n', "", KR),
    ("PIN check after the run removed", RUN, "pins || exit 12\n", "", KR),
    ("cell without timeout", RUN, 'timeout --kill-after=60 "$tmo" env -u PYTHONPATH', "env -u PYTHONPATH", KR),
    ("GPU query without timeout", RUN, "apps=$(timeout 60 nvidia-smi --query-compute-apps", "apps=$(nvidia-smi --query-compute-apps", KR),
    ("du without timeout", RUN, "out=$(timeout --kill-after=30 300 du -sb", "out=$(du -sb", KR),
    # ---------------- checker
    ("manifest sha check off", CHK, '    ok["manifest bytes = the fixed sha"] = got == want_sha\n', '    ok["manifest bytes = the fixed sha"] = True\n', KA),
    ("manifest version / complete check off", CHK,
     '    ok["manifest version 2 and complete"] = m.get("version") == 2 and m.get("complete") is True and not m.get("missing")\n',
     '    ok["manifest version 2 and complete"] = True\n', KA),
    ("manifest 9-entry check off", CHK,
     '    ok["exactly the 9 (dataset, seed) entries, each once"] = sorted(keys) == sorted((d, s) for d, _ in GRID for s in SEEDS)\n',
     '    ok["exactly the 9 (dataset, seed) entries, each once"] = True\n', KA),
    ("manifest P check off", CHK,
     '    ok["P = 44 / 9 / 9 by dataset"] = all((e.get("dataset"), e.get("upto")) in GRID for e in ents)\n',
     '    ok["P = 44 / 9 / 9 by dataset"] = True\n', KA),
    ("manifest expect check off", CHK,
     '        e.get("expect") == {"random_seed": str(e.get("seed")), "val_split_seed": "42"} for e in ents)\n', "        True for e in ents)\n", KA),
    ("manifest codon_input_mix check off", CHK,
     '        (e.get("expected_new_keys") or {}).get("codon_input_mix") == "top1" for e in ents)\n', "        True for e in ents)\n", KA),
    ("reference file check off", CHK, "            bad.append(k)\n", "            pass\n", KA),
    ("new-key source check off", CHK, '        bad.append("expected_new_keys_source")\n', "        pass\n", KA),
    ("runner rc check off", CHK, '    ok["runner rc 0"] = rcs is not None and rcs.get(t) == 0\n', '    ok["runner rc 0"] = True\n', KA),
    ("run-dir count check off", CHK,
     '    ok[f"exactly one run dir under {res}, none in the worktree result/"] = len(main) == 1 and not wt\n',
     '    ok[f"exactly one run dir under {res}, none in the worktree result/"] = True\n', KA),
    ("ambiguous entry read further", CHK, "    if len(main) == 1 and not wt and bad == []:", "    if len(main) == 1 and bad == []:", KA),
    ("changed-reference entry read further", CHK, "    if len(main) == 1 and not wt and bad == []:", "    if len(main) == 1 and not wt:", KA),
    ("route check off", CHK, '    ok["cell log names the round-7 route"] = ROUTE_LINE in txt\n', '    ok["cell log names the round-7 route"] = True\n', KA),
    ("Traceback check off", CHK, '    ok["cell log has no Traceback"] = bool(txt) and "Traceback" not in txt\n', '    ok["cell log has no Traceback"] = True\n', KA),
    ("reference-key check off", CHK, '    ok["no reference key missing"] = not sorted(set(r) - set(a))\n', '    ok["no reference key missing"] = True\n', KA),
    ("shared-key check off", CHK, '    ok["shared keys equal except save paths / date / tag / stop_after_epoch"] = not differ\n',
     '    ok["shared keys equal except save paths / date / tag / stop_after_epoch"] = True\n', KA),
    ("seeds re-allowed in the shared keys", CHK,
     'ALLOWED_DIFF = {"save_result_path", "save_log_path", "save_model_state_path", "date", "tag", "stop_after_epoch"}\n',
     'ALLOWED_DIFF = {"save_result_path", "save_log_path", "save_model_state_path", "date", "tag", "stop_after_epoch", "random_seed", "val_split_seed"}\n', KA),
    ("random_seed check off", CHK, '    ok[f"random_seed = {s} in both"] = a.get("random_seed") == s and r.get("random_seed") == s\n',
     '    ok[f"random_seed = {s} in both"] = True\n', KA),
    ("val_split_seed check off", CHK, '    ok["val_split_seed = 42 in both"] = a.get("val_split_seed") == "42" and r.get("val_split_seed") == "42"\n',
     '    ok["val_split_seed = 42 in both"] = True\n', KA),
    ("new-key set check off", CHK, '    ok["new keys = exactly the manifest\'s expected_new_keys (AMEND2)"] = set(new) == set(exp)\n',
     '    ok["new keys = exactly the manifest\'s expected_new_keys (AMEND2)"] = True\n', KA),
    ("new-key value check off", CHK,
     '    ok["every new key carries exactly the expected value"] = set(new) == set(exp) and all(new[k] == exp[k] for k in exp)\n',
     '    ok["every new key carries exactly the expected value"] = True\n', KA),
    ("stop check off", CHK, '    ok[f"stop_after_epoch = {STOP}"] = a.get("stop_after_epoch") == str(STOP)\n', '    ok[f"stop_after_epoch = {STOP}"] = True\n', KA),
    ("tag check off", CHK, '    ok["tag line names the CUR-B tag"] = f"[\'{e[\'curb_tag\']}\']" in a.get("tag", "")\n', '    ok["tag line names the CUR-B tag"] = True\n', KA),
    ("log epoch check off", CHK, '    ok[f"log.csv epochs 0..{STOP} in order"] = [r.get("epoch") for r in rows] == [str(i) for i in range(STOP + 1)]\n',
     '    ok[f"log.csv epochs 0..{STOP} in order"] = True\n', KA),
    ("log finite check off", CHK, "        all(finite(r.get(h)) for r in rows for h in ref_train)\n", "        True\n", KA),
    ("nest gate not called", CHK, '        r = _stage(ok, info, "nest", NG.gate, d, ref, int(e["upto"]))\n', "        r = None\n", KA),
    # ---------------- checker exception contract (supervision 4e CURB-ENTRY-ERROR-REPORT)
    ("stage exceptions propagate", CHK, '    except Exception as ex:\n        ok[f"{name}: evaluated without an exception"] = False\n',
     '    except ZeroDivisionError as ex:\n        ok[f"{name}: evaluated without an exception"] = False\n', KA),
    ("stage exception recorded as a pass", CHK, '        ok[f"{name}: evaluated without an exception"] = False\n',
     '        ok[f"{name}: evaluated without an exception"] = True\n', KA),
    ("entry backstop off", CHK, "            except Exception as ex:                                     # outside the stages",
     "            except ZeroDivisionError as ex:                             # outside the stages", KA),
    ("preflight per-entry catch off", CHK, '            b = _stage(pok, pinfo, "reference files", ref_files_ok, e)\n', "            b = ref_files_ok(e)\n", KA),
    ("unreadable manifest raises", CHK, "    except Exception as ex:                                             # an unreadable manifest",
     "    except ZeroDivisionError as ex:                                     # an unreadable manifest", KA),
    ("reference-stage error counted as no problem", CHK, '    ok["reference files still = the manifest sha"] = bad == []\n',
     '    ok["reference files still = the manifest sha"] = not bad\n', KA),
    ("gate pass ignores the entries", CHK, '        rec["pass"] = all(v["status"] == "PASS" for v in ents.values()) and len(ents) == 9\n', '        rec["pass"] = True\n', KA),
    ("preflight pass ignores missing references", CHK, '        rec["pass"] = not missing\n', '        rec["pass"] = True\n', KA),
]
if os.path.exists(WORK) or os.path.exists(WORK.rstrip("/") + "_pt"):
    sys.exit(f"{WORK} or its basetemp exists")
_st = os.statvfs(os.path.dirname(WORK.rstrip("/")))
if _st.f_bavail * _st.f_frsize / 2 ** 30 < 40:
    sys.exit("less than 40 GiB free; not starting")
shutil.copytree(SRC, WORK, ignore=shutil.ignore_patterns("out", "__pycache__", "suite_*", "pre_*", "PINS_*"))
files = sorted({m[1] for m in M})
base = {f: open(os.path.join(WORK, f)).read() for f in files}
env = {**os.environ, "GDNA_NUM_SEMANTIC_PARTS": "5", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
BT = WORK.rstrip("/") + "_pt"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def free_gib():
    st = os.statvfs(WORK)
    return st.f_bavail * st.f_frsize / 2 ** 30


def run(k, stop_first):
    if free_gib() < 30:
        sys.exit(f"free space {free_gib():.1f} GiB < 30 GiB; stopping (nothing deleted except this battery's own basetemp)")
    cmd = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", BT] + (["-x"] if stop_first else []) + \
          (["-k", k] if k else []) + ["tests/test_t2ct_curb.py"]
    r = subprocess.run(cmd, cwd=WORK, env=env, capture_output=True, text=True, timeout=3600)
    shutil.rmtree(BT, ignore_errors=True)
    t = (r.stdout + r.stderr).strip().splitlines()
    return r.returncode, (t[-1] if t else "")


tested = {f: sha(os.path.join(WORK, f)) for f in (RUN, CHK, "tests/test_t2ct_curb.py")}
assert all(tested[f] == sha(os.path.join(SRC, f)) for f in tested), "the copy differs from the source"
rc0, t0 = run("", False)
res = {"tested_sha256": tested, "baseline": {"rc": rc0, "tail": t0}, "mutants": []}
assert rc0 == 0 and "failed" not in t0 and "error" not in t0, ("baseline must pass", t0)
for name, f, old, new, k in M:
    txt = base[f]
    assert txt.count(old) == 1, (name, txt.count(old))
    with open(os.path.join(WORK, f), "w") as fh:
        fh.write(txt.replace(old, new))
    rc, t = run(k, True)
    with open(os.path.join(WORK, f), "w") as fh:
        fh.write(base[f])
    assert sha(os.path.join(WORK, f)) == tested.get(f, sha(os.path.join(WORK, f))), "restore failed"
    det = rc != 0 and bool(re.search(r"\d+ failed", t)) and "error" not in t
    res["mutants"].append({"name": name, "file": f, "k": k, "rc": rc, "tail": t, "detected": det})
    print(f"{name:50s} rc={rc} detected={det} :: {t}", flush=True)
res["detected"] = sum(m["detected"] for m in res["mutants"])
res["total"] = len(res["mutants"])
json.dump(res, open(OUT, "x"), indent=1)
print(f"DETECTED {res['detected']}/{res['total']}")
sys.exit(0 if res["detected"] == res["total"] else 1)
