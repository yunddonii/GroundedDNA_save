"""(2026-11-29, T2CT gate 1) mutation battery for tests/test_t2ct_gate1.py. Each mutant disables one whole condition in a COPY of
stageT2CT (never the real directory). DETECTED = pytest rc != 0 with at least one 'N failed' and no collection error.
Usage: run_gate1_mutants.py WORKDIR OUT_JSON"""
import json
import os
import re
import shutil
import subprocess
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
WORK, OUT = sys.argv[1], sys.argv[2]
M = [
    ("O3 row comparison off", "check_t2ct.py",
     '    ok[f"O3 rows 0..{upto} identical as strings in every column"] = ok["O1 same log.csv header"] and not bad\n',
     '    ok[f"O3 rows 0..{upto} identical as strings in every column"] = True\n'),
    ("O4 checkpoint comparison off", "check_t2ct.py",
     '    ok[f"O4 e{upto:03d} same keys and bit-identical tensors (new vs reference)"] = same\n',
     '    ok[f"O4 e{upto:03d} same keys and bit-identical tensors (new vs reference)"] = True\n'),
    ("O2 new-row count off", "check_t2ct.py",
     '    ok[f"O2 new rows are exactly epochs 0..{upto}"] = ei_n is not None and [r[ei_n] for r in rn] == want\n',
     '    ok[f"O2 new rows are exactly epochs 0..{upto}"] = True\n'),
    ("O5 sidecar off", "check_t2ct.py",
     '    ok[f"O5 new e{upto:03d} bytes = its runtime sidecar sha"] = NG.sidecar_ok(pn)\n',
     '    ok[f"O5 new e{upto:03d} bytes = its runtime sidecar sha"] = True\n'),
    ("seed re-allowed (AMEND1 F2 off)", "check_t2ct.py",
     'IGNORE = {"date", "save_result_path", "save_log_path", "save_model_state_path", "tag", "stop_after_epoch"}\n',
     'IGNORE = {"date", "save_result_path", "save_log_path", "save_model_state_path", "tag", "stop_after_epoch", "random_seed", "val_split_seed"}\n'),
    ("seed value check off", "check_t2ct.py",
     '        ok[f"{k} = {v} and = the reference"] = k in a and k in r and value(a[k], k) == v and value(r[k], k) == v\n',
     '        ok[f"{k} = {v} and = the reference"] = True\n'),
    ("new-key set check off", "check_t2ct.py",
     '    ok["new keys = the 6 TCX-BASE default keys + codon_input_mix"] = len(expected_new) == 6 and new == set(expected_new) | {"codon_input_mix"}\n',
     '    ok["new keys = the 6 TCX-BASE default keys + codon_input_mix"] = True\n'),
    ("w1 range off", "check_t2ct.py",
     '    ok["every observed w1 in [.5, 1] (AMEND1 F1)"] = bool(w1) and all(0.5 - 1e-6 <= v <= 1.0 + 1e-6 for v in w1)\n',
     '    ok["every observed w1 in [.5, 1] (AMEND1 F1)"] = True\n'),
    ("mix-active check off", "check_t2ct.py",
     '    ok["at least one TRAIN img changed > 0 (mix-active evidence; val not counted)"] = any(v > 0 for v in tr_ch)\n',
     '    ok["at least one TRAIN img changed > 0 (mix-active evidence; val not counted)"] = True\n'),
    ("mix-active counts val again (G1-TRAIN-POSITIVE off)", "check_t2ct.py",
     '    ok["at least one TRAIN img changed > 0 (mix-active evidence; val not counted)"] = any(v > 0 for v in tr_ch)\n',
     '    ok["at least one TRAIN img changed > 0 (mix-active evidence; val not counted)"] = any(v > 0 for v in tr_ch + va_ch)\n'),
    ("w10 finite check off (G1-FINITE-HEAD)", "gmech_harness.py",
     '            fin &= bool(torch.isfinite(l1).all() and torch.isfinite(l1b).all() and torch.isfinite(lm).all() and torch.isfinite(d).all())\n',
     '            fin &= True\n'),
    ("w10 bit-identical check off", "gmech_harness.py",
     '            eq &= bool(torch.equal(l1, l1b))\n', '            eq &= True\n'),
    ("start-PIN identity check off (G1-START-PIN)", "run_t2ct_gate1.sh",
     '[ "$(sha256sum $PINS | cut -c1-64)" = "$START_PIN_SHA" ] && cmp -s $PINS $OUT/PINS_at_start.txt || { echo "[t2ct-g1] the PIN file changed during the run"; exit 12; }\n', ''),
    ("df status ignored (G1-DF-STATUS)", "run_t2ct_gate1.sh",
     '  [ "$dfrc" -eq 0 ] || { echo "[t2ct-g1] df failed (rc $dfrc)"; return 1; }\n', ''),
    ("harness stage without timeout (G1-TIME-BOUND)", "run_t2ct_gate1.sh",
     '( cd $WT && timeout --kill-after=60 3600 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8', '( cd $WT && env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8'),
    ("runner ignores cell rc", "run_t2ct_gate1.sh",
     '[ $c1 -eq 0 ] && [ $c2 -eq 0 ] || { echo "[t2ct-g1] cell rc G-off=$c1 G-mech=$c2; no gate read"; exit 10; }\n', ''),
    ("runner skips the G-off gate rc", "run_t2ct_gate1.sh",
     ' > $OUT/goff_gate.log 2>&1 || { echo "[t2ct-g1] G-off gate FAILED"; exit 15; }\n', ' > $OUT/goff_gate.log 2>&1\n'),
    ("runner ignores extraction rc", "run_t2ct_gate1.sh",
     '    > $OUT/gmech_sr_e004.log 2>&1 || { echo "[t2ct-g1] SR extraction failed"; exit 16; }\n', '    > $OUT/gmech_sr_e004.log 2>&1\n'),
    ("runner ignores harness rc", "run_t2ct_gate1.sh",
     ' > $OUT/gmech_harness.log 2>&1 || { echo "[t2ct-g1] G-mech harness FAILED"; exit 17; }\n', ' > $OUT/gmech_harness.log 2>&1\n'),
    ("runner skips the PIN after", "run_t2ct_gate1.sh", 'pins || exit 12\n', ''),
    ("runner skips GPU idle check", "run_t2ct_gate1.sh", 'gpufree "${G[@]}" || exit 7\n', ''),
    ("runner skips disk floor", "run_t2ct_gate1.sh", 'floor || exit 6\n', ''),
    ("runner allows an existing out dir", "run_t2ct_gate1.sh",
     '[ ! -e $OUT ] || { echo "[t2ct-g1] $OUT exists; runs once"; exit 4; }\n', ''),
    ("runner skips the run-dir absence check", "run_t2ct_gate1.sh", 'nodir $TOFF $TMECH || exit 4\n', ''),
    ("runner skips run checks", "run_t2ct_gate1.sh",
     ' > $OUT/run_gmech.log 2>&1 || { echo "[t2ct-g1] G-mech run checks failed"; exit 11; }\n', ' > $OUT/run_gmech.log 2>&1\n'),
]
if os.path.exists(WORK) or os.path.exists(WORK.rstrip("/") + "_pt"):
    sys.exit(f"{WORK} or its basetemp exists")
_st = os.statvfs(os.path.dirname(WORK.rstrip("/")))
if _st.f_bavail * _st.f_frsize / 2 ** 30 < 40:
    sys.exit("less than 40 GiB free; not starting")
shutil.copytree(SRC, WORK, ignore=shutil.ignore_patterns("out", "__pycache__", "suite_*"))
files = sorted({m[1] for m in M})
base = {f: open(os.path.join(WORK, f)).read() for f in files}
env = {**os.environ, "GDNA_NUM_SEMANTIC_PARTS": "5", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}


BT = WORK.rstrip("/") + "_pt"                    # (incident 11-29) basetemp OUTSIDE the copied tree, removed after every run


def free_gib():
    st = os.statvfs(WORK)
    return st.f_bavail * st.f_frsize / 2 ** 30


def run():
    if free_gib() < 30:
        sys.exit(f"free space {free_gib():.1f} GiB < 30 GiB; stopping (nothing deleted except this battery's own basetemp)")
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", BT,
                        "tests/test_t2ct_gate1.py"], cwd=WORK, env=env, capture_output=True, text=True, timeout=1800)
    shutil.rmtree(BT, ignore_errors=True)
    t = (r.stdout + r.stderr).strip().splitlines()
    return r.returncode, (t[-1] if t else "")


rc0, t0 = run()
res = {"baseline": {"rc": rc0, "tail": t0}, "mutants": []}
assert rc0 == 0 and "failed" not in t0, ("baseline must pass", t0)
for name, f, old, new in M:
    txt = base[f]
    assert txt.count(old) == 1, (name, txt.count(old))
    with open(os.path.join(WORK, f), "w") as fh:
        fh.write(txt.replace(old, new))
    rc, t = run()
    with open(os.path.join(WORK, f), "w") as fh:
        fh.write(base[f])
    det = rc != 0 and bool(re.search(r"\d+ failed", t)) and "error" not in t
    res["mutants"].append({"name": name, "file": f, "rc": rc, "tail": t, "detected": det})
    print(f"{name:45s} rc={rc} detected={det} :: {t}", flush=True)
res["detected"] = sum(m["detected"] for m in res["mutants"])
res["total"] = len(res["mutants"])
json.dump(res, open(OUT, "w"), indent=1)
print(f"DETECTED {res['detected']}/{res['total']}")
sys.exit(0 if res["detected"] == res["total"] else 1)
