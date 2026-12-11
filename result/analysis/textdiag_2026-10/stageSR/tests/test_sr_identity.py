"""Identity guards of run_sr_extract.sh / sr_preflight.py (audit_WD_results_SR_identity_BB_control_20261125 S3 / S4).
FAKE files only. The untampered fake environment is checked with the helper alone (positive control: the checks CAN
pass); the launcher itself is only ever run on a tampered environment, and every case must stop before any extraction
and leave no output."""
import hashlib
import json
import os
import re
import shutil
import subprocess

import pytest

import sr_preflight as PF

SRC = os.environ.get("SR_SRC", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAUNCHER = os.path.join(SRC, "run_sr_extract.sh")
HELPER = os.path.join(SRC, "sr_preflight.py")
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _env(tmp_path, launcher=LAUNCHER, helper=HELPER):
    t = tmp_path
    run = t / "run"
    epd = run / "epoch_ckpt" / "e009"
    epd.mkdir(parents=True)
    ck = epd / "model_state_dict.pth"
    ck.write_bytes(b"fake checkpoint bytes")
    (epd / "model_state_dict.pth.runtime.json").write_text('{"fake": 1}')
    (epd / "args.txt").write_text("garbage-not-a-real-args-file\n")
    (run / "config.pt").write_bytes(b"fake config")
    stored = t / "stored_mideval.json"
    stored.write_text('{"eval_mAP_at_R": 0.5}')
    (t / "src").mkdir()
    for n in ("shared_a.py", "shared_b.py"):
        (t / "src" / n).write_text(f"# {n}\n")
    (t / "data.json").write_text("{}")
    pins = {"sources": {str(t / "src" / n): _sha(t / "src" / n) for n in ("shared_a.py", "shared_b.py")},
            "data": {str(t / "data.json"): _sha(t / "data.json")},
            "launcher_sha256": _sha(launcher), "helper_sha256": _sha(helper)}
    pp = t / "PINS.json"
    pp.write_text(json.dumps(pins))
    entries = []
    for arm, ds, seed in sorted(PF.EXPECTED, key=str):
        entries.append({"arm": arm, "dataset": ds, "seed": seed, "run_dir": str(run), "epoch_dir": str(epd),
                        "checkpoint": str(ck), "checkpoint_sha256": _sha(ck),
                        "args_sha256": _sha(epd / "args.txt"),
                        "runtime_sha256": _sha(epd / "model_state_dict.pth.runtime.json"),
                        "config_sha256": _sha(run / "config.pt"),
                        "stored_record": {"path": str(stored), "epoch": 9}, "stored_record_sha256": _sha(stored),
                        "stored_mAP_at_R": 0.5, "out_npz": str(t / "out" / f"{arm}_{ds}_s{seed}.npz"),
                        "timeout_s": 30, "threads": 1})
    man = {"n_entries": 21, "n_problems": 0, "entries": entries, "pins": {"path": str(pp), "sha256": _sha(pp)}}
    return man, t


def _write(man, t):
    p = t / "manifest.json"
    p.write_text(json.dumps(man))
    return str(p)


def _launch(man_path, launcher=LAUNCHER):
    return subprocess.run(["bash", launcher, man_path], capture_output=True, text=True, timeout=600)


def _assert_nothing_ran(r, t, allowed=()):
    out = t / "out"
    files = sorted(str(x) for x in out.rglob("*")) if out.exists() else []
    assert files == sorted(str(x) for x in allowed), files
    assert not re.search(r"\d+/\d+ \S+ \S+ s\d+ run ", r.stdout), r.stdout   # no per-entry extraction start line


def test_positive_control_untampered_fake_env_passes_the_checks(tmp_path):
    man, t = _env(tmp_path)
    mp = _write(man, t)
    for args in (["preflight", mp, LAUNCHER], ["entry", mp, "0", LAUNCHER], ["entry", mp, "20", LAUNCHER]):
        r = subprocess.run([PY, HELPER] + args, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0 and " ok" in r.stdout, (args, r.stdout, r.stderr)


@pytest.mark.parametrize("target,msg", [
    ("run/epoch_ckpt/e009/args.txt", "args.txt hash mismatch"),
    ("run/epoch_ckpt/e009/model_state_dict.pth.runtime.json", "runtime sidecar hash mismatch"),
    ("run/config.pt", "run config.pt hash mismatch"),
    ("run/epoch_ckpt/e009/model_state_dict.pth", "checkpoint hash mismatch"),
])
def test_tampered_entry_input_stops_before_extraction(tmp_path, target, msg):
    man, t = _env(tmp_path)
    mp = _write(man, t)
    with open(t / target, "ab") as f:
        f.write(b" tampered")
    r = _launch(mp)
    assert r.returncode == 5 and msg in r.stdout and "pre-check ok" in r.stdout, r.stdout
    _assert_nothing_ran(r, t)


@pytest.mark.parametrize("target,msg", [
    ("stored_mideval.json", "stored reference record changed"),
    ("src/shared_a.py", "pinned file changed"),
    ("data.json", "pinned file changed"),
    ("PINS.json", "pins file missing or changed"),
])
def test_tampered_reference_or_pin_stops_in_preflight(tmp_path, target, msg):
    man, t = _env(tmp_path)
    mp = _write(man, t)
    with open(t / target, "ab") as f:
        f.write(b" ")
    r = _launch(mp)
    assert r.returncode == 2 and msg in r.stdout, r.stdout
    _assert_nothing_ran(r, t)


def test_tampered_launcher_stops(tmp_path):
    man, t = _env(tmp_path)
    mp = _write(man, t)
    d = t / "copy"
    d.mkdir()
    shutil.copy2(LAUNCHER, d / "run_sr_extract.sh")
    shutil.copy2(HELPER, d / "sr_preflight.py")
    with open(d / "run_sr_extract.sh", "a") as f:
        f.write("# tampered\n")
    r = _launch(mp, launcher=str(d / "run_sr_extract.sh"))
    assert r.returncode == 2 and "launcher hash differs" in r.stdout, r.stdout
    _assert_nothing_ran(r, t)


def test_tampered_helper_stops(tmp_path):
    man, t = _env(tmp_path)
    mp = _write(man, t)
    d = t / "copy"
    d.mkdir()
    shutil.copy2(LAUNCHER, d / "run_sr_extract.sh")
    shutil.copy2(HELPER, d / "sr_preflight.py")
    with open(d / "sr_preflight.py", "a") as f:
        f.write("# tampered\n")
    r = _launch(mp, launcher=str(d / "run_sr_extract.sh"))
    assert r.returncode == 2 and "preflight helper hash differs" in r.stdout, r.stdout
    _assert_nothing_ran(r, t)


def _mutate_entries(kind, man):
    ents = man["entries"]
    if kind == "duplicate":
        ents.append(dict(ents[0], out_npz=ents[0]["out_npz"].replace(".npz", "_dup.npz")))
    elif kind == "missing":
        ents.pop(3)
    elif kind == "wrong_seed":
        e = next(e for e in ents if e["seed"] == 44)
        e["seed"] = 45
    elif kind == "duplicate_output":
        ents[1]["out_npz"] = ents[0]["out_npz"]
    elif kind == "problem":
        ents[2]["problem"] = " fake problem"
    return man


@pytest.mark.parametrize("kind,msgs", [
    ("duplicate", ["entry count 22 != 21", "duplicate entry"]),
    ("missing", ["entry count 20 != 21", "arm-dataset-seed set differs"]),
    ("wrong_seed", ["arm-dataset-seed set differs"]),
    ("duplicate_output", ["duplicate output path"]),
    ("problem", ["entry problem"]),
])
def test_structural_manifest_errors_stop(tmp_path, kind, msgs):
    man, t = _env(tmp_path)
    mp = _write(_mutate_entries(kind, man), t)
    r = _launch(mp)
    assert r.returncode == 2 and all(m in r.stdout for m in msgs), r.stdout
    _assert_nothing_ran(r, t)


def test_count_fields_are_not_trusted(tmp_path):
    man, t = _env(tmp_path)
    man["entries"].pop(0)
    man["n_entries"] = 21                                               # the count field lies
    r = _launch(_write(man, t))
    assert r.returncode == 2 and "entry count 20 != 21" in r.stdout
    _assert_nothing_ran(r, t)


def test_existing_output_stops(tmp_path):
    man, t = _env(tmp_path)
    mp = _write(man, t)
    (t / "out").mkdir()
    pre = t / "out" / "CPD_coco_s42.json"
    pre.write_text("{}")
    r = _launch(mp)
    assert r.returncode == 2 and "output exists" in r.stdout
    _assert_nothing_ran(r, t, allowed=[pre])


def test_start_marker_matches_the_launcher_line():
    # the "nothing ran" assertion must be able to fail: the launcher's real start line matches the marker
    src = open(LAUNCHER).read()
    assert 'echo "[sr-extract] $((i+1))/$N $arm $ds s$seed run $(date' in src
    assert re.search(r"\d+/\d+ \S+ \S+ s\d+ run ", "[sr-extract] 1/21 CPD coco s42 run 03:33:30 timeout 7200s threads 8")
