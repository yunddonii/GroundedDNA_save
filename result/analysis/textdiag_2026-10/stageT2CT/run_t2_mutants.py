"""(2026-11-29, T2CT T2 cells) mutation battery for tests/test_t2ct_t2.py. Each mutant disables one WHOLE condition of run_t2ct_t2.sh
(the arm-specific parts and a set of the inherited CUR-B contract lines) or check_t2ct_t2.py, in a COPY of stageT2CT (never the real
directory). DETECTED = pytest rc != 0 with at least one 'N failed' in the last line and no 'error' (a collection error is not a detection).
The basetemp lies OUTSIDE the copy and is removed after every run; free space must be >= 40 GiB to start and >= 30 GiB before every run.
Records the sha256 of the tested files. Usage: run_t2_mutants.py WORKDIR OUT_JSON"""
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
RUN, CHK, TEST = "run_t2ct_t2.sh", "check_t2ct_t2.py", "tests/test_t2ct_t2.py"
KR = "runner or path_check"                             # runner mutants: the runner / path-check tests
KC = "not runner"                                       # checker mutants: every checker-level test
M = [
    # ---------------- runner: arm-specific parts
    ("CPDT2 reads the CURT2 manifest", RUN, '  CPDT2) MAN=$MAN_CPDT2; MAN_SHA=$MAN_CPDT2_SHA; TAGS=("${TAGS_CPDT2[@]}") ;;\n',
     '  CPDT2) MAN=$MAN_CURT2; MAN_SHA=$MAN_CURT2_SHA; TAGS=("${TAGS_CPDT2[@]}") ;;\n', KR),
    ("unknown arm accepted as CURT2", RUN, '  *) echo "usage: run_t2ct_t2.sh CURT2|CPDT2 \\"G0 G1 G2 G3 G4 G5\\""; exit 2 ;;\n',
     '  *) MAN=$MAN_CURT2; MAN_SHA=$MAN_CURT2_SHA; TAGS=("${TAGS_CURT2[@]}") ;;\n', KR),
    ("one output dir for both arms", RUN, "OUT=$T/out/${ARM,,}\n", "OUT=$T/out/t2\n", KR),
    ("argument count not checked", RUN, "ARG=${2:-}; [ $# -eq 2 ] || {", "ARG=${2:-}; [ $# -ge 2 ] || {", KR),
    ("CUR-B evidence block skipped", RUN, 'if [ "$ARM" = CURT2 ]; then\n', "if false; then\n", KR),
    ("CURB_OK bytes check removed", RUN,
     '  [ "$(filesha $CURBOK)" = "$CURBOK_SHA" ] || { echo "[t2ct-t2 $ARM] CURB_OK.json is not the recorded file"; exit 8; }\n', "", KR),
    ("CUR-B gate bytes check removed", RUN,
     '  [ "$(filesha $CURBG)" = "$CURBG_SHA" ] || { echo "[t2ct-t2 $ARM] the CUR-B G-nest gate record is not the recorded file"; exit 8; }\n', "", KR),
    ("CUR-B status check removed", RUN,
     "  [ \"$(filesha $CURBST)\" = \"$CURBST_SHA\" ] && grep -qx 'rc=0' $CURBST || { echo \"[t2ct-t2 $ARM] the CUR-B tmux status is not the recorded rc=0 file\"; exit 8; }\n",
     "", KR),
    ("CURB_OK content condition off", RUN,
     "assert d['pass'] is True and len(d['entries']) == 9 and all(v == 'PASS' for v in d['entries'].values()) and d['pins_sha256'] == d['start_pins_sha256'] == d['pins_at_start_copy_sha256'] == sys.argv[3] and d['gnest_gate_sha256'] == sys.argv[4]; ",
     "", KR),
    ("CUR-B gate content condition off", RUN,
     "assert g['pass'] is True and len(g['entries']) == 9 and all(v['status'] == 'PASS' for v in g['entries'].values())\"", "pass\"", KR),
    ("T2 preflight rc ignored", RUN,
     '  > $OUT/t2_preflight.log 2>&1 || { echo "[t2ct-t2 $ARM] T2 preflight FAILED (the arm rule, the base record or a base file): zero cells started"; exit 9; }\n',
     "  > $OUT/t2_preflight.log 2>&1\n", KR),
    ("path check: tag condition off", RUN, "assert mt == sorted(tags), (mt, sorted(tags))\n", "pass\n", KR),
    ("path check: /data condition off", RUN, "            bad.append((t, tok, os.path.realpath(tok)))\n", "            pass\n", KR),
    ("T2 gate rc ignored", RUN,
     '[ $grc -eq 0 ] || { echo "[t2ct-t2 $ARM] T2 gate FAILED (rc $grc): see $OUT/t2_gate.json for the entries NOT ESTABLISHED"\n'
     "  size_ok_all; pins; exit 15; }\n", "", KR),
    # ---------------- runner: inherited CUR-B contract lines
    ("out-exists check removed", RUN, '[ ! -e $OUT ] || { echo "[t2ct-t2 $ARM] $OUT exists; runs once"; exit 4; }\n', "", KR),
    ("construction check removed", RUN,
     '( cd $T && timeout --kill-after=30 600 env GDNA_NUM_SEMANTIC_PARTS=5 $PY -I gen_t2ct.py --check > /dev/null ) || { echo "[t2ct-t2 $ARM] construction check failed"; exit 5; }\n',
     "", KR),
    ("gate-1 status check removed", RUN,
     "[ \"$(filesha $G1ST)\" = \"$G1ST_SHA\" ] && grep -qx 'rc=0' $G1ST || { echo \"[t2ct-t2 $ARM] the gate-1 tmux status is not the recorded rc=0 file\"; exit 8; }\n",
     "", KR),
    ("applied-tree check removed", RUN,
     '( cd $APPLIED_TREE && timeout --kill-after=10 120 sha256sum -c --quiet $APPLIED ) || { echo "[t2ct-t2 $ARM] the shared tree is not the applied source"; exit 8; }\n',
     "", KR),
    ("run-dir absence check removed", RUN, 'nodir "${TAGS[@]}" || exit 4\n', "", KR),
    ("df status ignored", RUN, '  [ "$dfrc" -eq 0 ] || { echo "[t2ct-t2 $ARM] df failed (rc $dfrc)"; return 1; }\n', "", KR),
    ("GPU idle check removed", RUN, 'gpufree "${G[@]}" || exit 7\n', "", KR),
    ("GPU query without timeout", RUN, "apps=$(timeout 60 nvidia-smi --query-compute-apps", "apps=$(nvidia-smi --query-compute-apps", KR),
    ("cell rc ignored", RUN,
     '[ $crc -eq 0 ] && [ "$n0" -eq 9 ] && [ "$(wc -l < $OUT/cells.txt)" -eq 9 ] || {\n'
     '  echo "[t2ct-t2 $ARM] at least one cell failed (rc 0: $n0 of 9): $(tr \'\\n\' \' \' < $OUT/cells.txt); not started: $(tr \'\\n\' \' \' < $OUT/not_started.txt); no gate read"; exit 10; }\n',
     "", KR),
    ("NUS and Flickr run in parallel on one GPU", RUN,
     'for i in 3 4 5; do ( queue ${G[$i]} ${U[$i]} "${TAGS[$i]}:$TMO_NUS" "${TAGS[$((i + 3))]}:$TMO_FLICKR" ) & pids+=($!); done\n',
     'for i in 3 4 5; do ( queue ${G[$i]} ${U[$i]} "${TAGS[$i]}:$TMO_NUS" ) & pids+=($!); ( queue ${G[$i]} ${U[$i]} "${TAGS[$((i + 3))]}:$TMO_FLICKR" ) & pids+=($!); done\n', KR),
    ("size caps removed", RUN, "size_ok_all || exit 13\n", "", KR),
    ("start-PIN identity check removed", RUN,
     '[ "$(sha256sum $PINS | cut -c1-64)" = "$START_PIN_SHA" ] && cmp -s $PINS $OUT/PINS_at_start.txt || { echo "[t2ct-t2 $ARM] the PIN file changed during the run"; exit 12; }\n',
     "", KR),
    ("PIN check after the run removed", RUN, "pins || exit 12\n", "", KR),
    # ---------------- checker: manifest
    ("manifest sha check off", CHK, '    ok["manifest bytes = the fixed sha"] = got == want_sha\n', '    ok["manifest bytes = the fixed sha"] = True\n', KC),
    ("manifest version / complete / arm check off", CHK,
     '    ok["manifest version 1, complete, arm = the runner\'s arm"] = rule is not None and m.get("version") == 1 and \\\n'
     '        m.get("complete") is True and not m.get("missing") and m.get("arm") == arm\n',
     '    ok["manifest version 1, complete, arm = the runner\'s arm"] = True\n', KC),
    ("manifest 9-entry check off", CHK,
     '    ok["exactly the 9 (dataset, seed) entries, each once"] = sorted(keys) == sorted((d, s) for d in PMAP for s in SEEDS)\n',
     '    ok["exactly the 9 (dataset, seed) entries, each once"] = True\n', KC),
    ("manifest P / L / checkpoint check off", CHK,
     '        e.get("P") == PMAP.get(e.get("dataset")) and e.get("L") == L and e.get("ckpt_epochs") == CKPT_EPOCHS for e in ents)\n',
     "        True for e in ents)\n", KC),
    ("manifest arm-rule check off", CHK,
     '    ok["every entry carries the arm\'s fixed rule (tags, expected args, changed / new keys, base values)"] = rule is not None and all(\n',
     '    ok["every entry carries the arm\'s fixed rule (tags, expected args, changed / new keys, base values)"] = True or all(\n', KC),
    ("manifest failure still reads the entries", CHK, "    if not all(mok.values()):\n", "    if False:\n", KC),
    ("unreadable manifest raises", CHK, "    except Exception as ex:                                             # an unreadable manifest",
     "    except ZeroDivisionError as ex:                                     # an unreadable manifest", KC),
    # ---------------- checker: base record / base files / base content
    ("base record sha not checked", CHK, "    if not (path and os.path.isfile(path) and G.sha(path) == want):\n",
     "    if not (path and os.path.isfile(path)):\n", KC),
    ("CURB_OK record content off", CHK, '        return os.path.basename(path) == "CURB_OK.json" and rec.get("pass") is True',
     '        return True or os.path.basename(path) == "CURB_OK.json" and rec.get("pass") is True', KC),
    ("G-reuse record content off", CHK, '    return os.path.basename(path) == "GREUSE_MANIFEST.json" and rec.get("complete") is True',
     '    return True or os.path.basename(path) == "GREUSE_MANIFEST.json" and rec.get("complete") is True', KC),
    ("base file sha check off", CHK,
     '    return [k for k, r in e["files"].items() if not (r.get("exists") and os.path.isfile(r["path"]) and G.sha(r["path"]) == r["sha256"])]\n',
     "    return []\n", KC),
    ("base seed / split / stop check off", CHK,
     '        b.get("random_seed") == s and b.get("val_split_seed") == "42" and b.get("stop_after_epoch") == str(L)\n', "        True\n", KC),
    ("base tag check off", CHK, '    ok["base args: tag line names the base tag"] = f"[\'{e[\'base_tag\']}\']" in b.get("tag", "")\n',
     '    ok["base args: tag line names the base tag"] = True\n', KC),
    ("base values check off", CHK, '    ok["base args: the arm\'s base values"] = all(b.get(k) == v for k, v in e["base_values"].items())\n',
     '    ok["base args: the arm\'s base values"] = True\n', KC),
    ("base absent-key check off", CHK, '    ok["base args: the arm\'s absent keys are absent"] = all(k not in b for k in e["base_absent"])\n',
     '    ok["base args: the arm\'s absent keys are absent"] = True\n', KC),
    ("base log length check off", CHK, '    ok["base log: epochs 0..59 in order"] = [r.get("epoch") for r in rows] == [str(i) for i in range(L + 1)]\n',
     '    ok["base log: epochs 0..59 in order"] = True\n', KC),
    ("base content read although a base file changed", CHK, 'base_content_ok, e) if b == [] else None\n', 'base_content_ok, e) if b is not None else None\n', KC),
    ("preflight pass ignores base problems", CHK, '        rec["pass"] = all(pok.values()) and not problems\n', '        rec["pass"] = all(pok.values())\n', KC),
    ("preflight pass ignores the base record", CHK, '        rec["pass"] = all(pok.values()) and not problems\n', '        rec["pass"] = not problems\n', KC),
    # ---------------- checker: args
    ("base-key check off", CHK, '    ok["no base key missing"] = not sorted(set(r) - set(a))\n', '    ok["no base key missing"] = True\n', KC),
    ("new-key set check off", CHK, '    ok["new keys = exactly the arm\'s new keys"] = set(new) == set(exp)\n',
     '    ok["new keys = exactly the arm\'s new keys"] = True\n', KC),
    ("new-key value check off", CHK,
     '    ok["every new key carries exactly the expected value"] = set(new) == set(exp) and all(new[k] == v for k, v in exp.items())\n',
     '    ok["every new key carries exactly the expected value"] = True\n', KC),
    ("shared-key check off", CHK,
     '    ok["shared keys equal except save paths / date / tag, apart from exactly the arm\'s changed keys"] = set(differ) == set(e["changed"])\n',
     '    ok["shared keys equal except save paths / date / tag, apart from exactly the arm\'s changed keys"] = True\n', KC),
    ("shared-key check accepts a subset", CHK, '= set(differ) == set(e["changed"])\n', '= set(differ) <= set(e["changed"])\n', KC),
    ("changed-value check off", CHK,
     '    ok["every changed key goes exactly base value -> T2 value"] = all(r.get(k) == b and a.get(k) == t for k, (b, t) in e["changed"].items())\n',
     '    ok["every changed key goes exactly base value -> T2 value"] = True\n', KC),
    ("mix value check off", CHK, '    ok[f"codon_input_mix = {MIX}"] = a.get("codon_input_mix") == MIX\n', '    ok[f"codon_input_mix = {MIX}"] = True\n', KC),
    ("seeds and stop ignored in the shared keys", CHK, 'IGNORE = {"save_result_path", "save_log_path", "save_model_state_path", "date", "tag"}\n',
     'IGNORE = {"save_result_path", "save_log_path", "save_model_state_path", "date", "tag", "random_seed", "val_split_seed", "stop_after_epoch"}\n', KC),
    ("random_seed check off", CHK, '    ok[f"random_seed = {s} in both"] = a.get("random_seed") == s and r.get("random_seed") == s\n',
     '    ok[f"random_seed = {s} in both"] = True\n', KC),
    ("val_split_seed check off", CHK, '    ok["val_split_seed = 42 in both"] = a.get("val_split_seed") == "42" and r.get("val_split_seed") == "42"\n',
     '    ok["val_split_seed = 42 in both"] = True\n', KC),
    ("stop check off", CHK, '    ok[f"stop_after_epoch = {L} in both"] = a.get("stop_after_epoch") == str(L) and r.get("stop_after_epoch") == str(L)\n',
     '    ok[f"stop_after_epoch = {L} in both"] = True\n', KC),
    ("tag check off", CHK, '    ok["tag line names the T2 tag"] = f"[\'{e[\'t2_tag\']}\']" in a.get("tag", "")\n', '    ok["tag line names the T2 tag"] = True\n', KC),
    # ---------------- checker: log
    ("log epoch check off", CHK, '    ok[f"log.csv epochs 0..{L} in order"] = [r.get("epoch") for r in rows] == [str(i) for i in range(L + 1)]\n',
     '    ok[f"log.csv epochs 0..{L} in order"] = True\n', KC),
    ("log header check off", CHK, '    ok["header = the base header plus exactly the 32 codon_mix columns"] = bool(hb) and \\\n',
     '    ok["header = the base header plus exactly the 32 codon_mix columns"] = True or \\\n', KC),
    ("log header order not checked", CHK, "        [h for h in hn if h not in set(cols)] == hb and sorted(set(hn) - set(hb)) == sorted(cols)",
     "        sorted(h for h in hn if h not in set(cols)) == sorted(hb) and sorted(set(hn) - set(hb)) == sorted(cols)", KC),
    ("log base-train finite check off", CHK, "        all(G.finite(r.get(h)) for r in rows for h in base_train)\n", "        True\n", KC),
    ("log mix finite check off", CHK,
     '    ok["train img / train txt / val img mix diagnostics finite in every row"] = bool(rows) and all(G.finite(r.get(c)) for r in rows for c in must)\n',
     '    ok["train img / train txt / val img mix diagnostics finite in every row"] = True\n', KC),
    ("log w1 range check off", CHK, '    ok["every observed w1 in [.5, 1] (AMEND1 F1)"] = bool(w1) and all(0.5 - 1e-6 <= v <= 1.0 + 1e-6 for v in w1)\n',
     '    ok["every observed w1 in [.5, 1] (AMEND1 F1)"] = True\n', KC),
    ("log changed range check off", CHK, '    ok["every observed changed in [0, 1]"] = bool(ch) and all(-1e-9 <= v <= 1.0 + 1e-9 for v in ch)\n',
     '    ok["every observed changed in [0, 1]"] = True\n', KC),
    ("log mix-active check off", CHK, '    ok["at least one TRAIN img changed > 0 (mix-active evidence; val not counted)"] = any(v > 0 for v in tr)\n',
     '    ok["at least one TRAIN img changed > 0 (mix-active evidence; val not counted)"] = True\n', KC),
    ("log mix-active counts validation", CHK, 'if c.startswith("train_codon_mix_img_changed_") and G.finite(r.get(c))]\n',
     'if "_codon_mix_img_changed_" in c and G.finite(r.get(c))]\n', KC),
    # ---------------- checker: checkpoints
    ("checkpoint sidecar check off", CHK, '        ok[f"e{ep:03d} present and bytes = its runtime sidecar sha"] = G.NG.sidecar_ok(p)\n',
     '        ok[f"e{ep:03d} present and bytes = its runtime sidecar sha"] = True\n', KC),
    ("checkpoint keys check off", CHK,
     '        ok[f"e{ep:03d} same state_dict keys, shapes and dtypes as the base e{ep:03d}"] = os.path.isfile(p) and _keys_shapes(p) == _keys_shapes(b)\n',
     '        ok[f"e{ep:03d} same state_dict keys, shapes and dtypes as the base e{ep:03d}"] = True\n', KC),
    ("checkpoint keys only (no shape / dtype)", CHK,
     '    return {k: (tuple(v.shape), str(v.dtype)) if torch.is_tensor(v) else ("non-tensor", type(v).__name__) for k, v in sd.items()}\n',
     "    return set(sd)\n", KC),
    ("checkpoint keys at P only", CHK, '    for ep in (e["P"], e["L"]):\n', '    for ep in (e["P"],):\n', KC),
    # ---------------- checker: entry
    ("base-files item off", CHK, '    ok["base files still = the manifest sha"] = bad == []\n', '    ok["base files still = the manifest sha"] = True\n', KC),
    ("runner rc check off", CHK, '    ok["runner rc 0"] = rcs is not None and rcs.get(t) == 0\n', '    ok["runner rc 0"] = True\n', KC),
    ("run-dir count check off", CHK,
     '    ok[f"exactly one run dir under {res}, none in the worktree result/"] = len(main) == 1 and not wt\n',
     '    ok[f"exactly one run dir under {res}, none in the worktree result/"] = True\n', KC),
    ("ambiguous entry read further", CHK, "    if len(main) == 1 and not wt and bad == []:", "    if len(main) == 1 and bad == []:", KC),
    ("changed-base entry read further", CHK, "    if len(main) == 1 and not wt and bad == []:", "    if len(main) == 1 and not wt:", KC),
    ("route check off", CHK, '    ok["cell log names the round-7 route"] = G.ROUTE_LINE in txt\n', '    ok["cell log names the round-7 route"] = True\n', KC),
    ("Traceback check off", CHK, '    ok["cell log has no Traceback"] = bool(txt) and "Traceback" not in txt\n', '    ok["cell log has no Traceback"] = True\n', KC),
    ("checkpoint stage not called", CHK, '        r = G._stage(ok, info, "checkpoints", check_ckpts, d, e)\n', "        r = None\n", KC),
    ("gate pass ignores the entries", CHK, '        rec["pass"] = all(v["status"] == "PASS" for v in ents.values()) and len(ents) == 9\n', '        rec["pass"] = True\n', KC),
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
          (["-k", k] if k else []) + [TEST]
    r = subprocess.run(cmd, cwd=WORK, env=env, capture_output=True, text=True, timeout=3600)
    shutil.rmtree(BT, ignore_errors=True)
    t = (r.stdout + r.stderr).strip().splitlines()
    return r.returncode, (t[-1] if t else "")


tested = {f: sha(os.path.join(WORK, f)) for f in (RUN, CHK, TEST)}
assert all(tested[f] == sha(os.path.join(SRC, f)) for f in tested), "the copy differs from the source"
for name, f, old, new, k in M:
    assert base[f].count(old) == 1, (name, base[f].count(old))
rc0, t0 = run("", False)
res = {"tested_sha256": tested, "baseline": {"rc": rc0, "tail": t0}, "mutants": []}
assert rc0 == 0 and "failed" not in t0 and "error" not in t0, ("baseline must pass", t0)
for name, f, old, new, k in M:
    txt = base[f]
    with open(os.path.join(WORK, f), "w") as fh:
        fh.write(txt.replace(old, new))
    rc, t = run(k, True)
    with open(os.path.join(WORK, f), "w") as fh:
        fh.write(base[f])
    assert sha(os.path.join(WORK, f)) == tested.get(f, sha(os.path.join(WORK, f))), "restore failed"
    det = rc != 0 and bool(re.search(r"\d+ failed", t)) and "error" not in t
    res["mutants"].append({"name": name, "file": f, "k": k, "rc": rc, "tail": t, "detected": det})
    print(f"{name:55s} rc={rc} detected={det} :: {t}", flush=True)
res["detected"] = sum(m["detected"] for m in res["mutants"])
res["total"] = len(res["mutants"])
json.dump(res, open(OUT, "x"), indent=1)
print(f"DETECTED {res['detected']}/{res['total']}")
sys.exit(0 if res["detected"] == res["total"] else 1)
