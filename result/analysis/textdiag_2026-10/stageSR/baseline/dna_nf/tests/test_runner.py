"""Runner refusals and the dry path, always on a COPY of run_nf.sh with NF_DRY=1 (no python step can run for real)."""
import hashlib
import os
import subprocess

import nf_common as N

NF_DIR = os.path.dirname(os.path.abspath(N.__file__))
RUNNER = os.path.join(NF_DIR, "run_nf.sh")
REAL_MAN = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline/dna_nf/manifest/NF_MANIFEST_s42.json"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def runner_copy(tmp_path, man_sha):
    txt = open(RUNNER).read()
    lines = [("MAN_SHA=" + man_sha) if ln.startswith("MAN_SHA=") else ln for ln in txt.splitlines()]
    p = tmp_path / "run_nf_copy.sh"
    p.write_text("\n".join(lines) + "\n")
    return str(p)


def good_pins(tmp_path):
    f = tmp_path / "pinned.txt"
    f.write_text("x")
    pins = tmp_path / "PINS_ok.txt"
    pins.write_text(f"{sha(str(f))}  {f}\n")
    return str(pins)


def run(script, out, pins, extra_env=None):
    env = {**os.environ, "NF_DRY": "1", "NF_PINS": pins, **(extra_env or {})}
    r = subprocess.run(["bash", script, out], capture_output=True, text=True, env=env, timeout=120)
    return r.returncode, r.stdout + r.stderr


def test_placeholder_refused(tmp_path):
    rc, log = run(runner_copy(tmp_path, "@MAN_SHA@"), str(tmp_path / "out"), good_pins(tmp_path))
    assert rc == 2 and "placeholder" in log and not (tmp_path / "out").exists()


def test_existing_output_refused(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    rc, log = run(runner_copy(tmp_path, sha(REAL_MAN)), str(out), good_pins(tmp_path))
    assert rc == 2 and "exists" in log and "DRY:" not in log


def test_manifest_sha_refused(tmp_path):
    rc, log = run(runner_copy(tmp_path, "0" * 64), str(tmp_path / "out"), good_pins(tmp_path))
    assert rc == 2 and "manifest sha mismatch" in log and not (tmp_path / "out").exists()


def test_pin_refused(tmp_path):
    bad = tmp_path / "PINS_bad.txt"
    f = tmp_path / "pinned.txt"
    f.write_text("x")
    bad.write_text(f"{'0' * 64}  {f}\n")
    rc, log = run(runner_copy(tmp_path, sha(REAL_MAN)), str(tmp_path / "out"), str(bad))
    assert rc == 3 and "PIN verify failed before" in log and not (tmp_path / "out").exists()


def test_dry_path_lists_every_step(tmp_path):
    rc, log = run(runner_copy(tmp_path, sha(REAL_MAN)), str(tmp_path / "out"), good_pins(tmp_path))
    assert rc == 0, log
    dry = [ln for ln in log.splitlines() if ln.startswith("DRY:")]
    assert len(dry) == 2 + 1 + 29 + 2 + 1, len(dry)
    assert sum("--dataset coco" in d for d in dry) == 3
    assert sum("nf_score.py" in d for d in dry) == 3 and "pins_post=ok" in log and "control passed" in log
    first_nus = next(i for i, d in enumerate(dry) if "--dataset nus" in d)
    assert all("--dataset coco" in d for d in dry[:3]) and first_nus == 3     # the control runs first


def test_control_fail_closed_score(tmp_path):
    rc, log = run(runner_copy(tmp_path, sha(REAL_MAN)), str(tmp_path / "out"), good_pins(tmp_path),
                  {"NF_DRY_FAIL": "control_score_coco"})
    assert rc == 4 and "control passed" not in log and "--dataset nus" not in log and (tmp_path / "out").exists()


def test_control_fail_closed_extraction(tmp_path):
    rc, log = run(runner_copy(tmp_path, sha(REAL_MAN)), str(tmp_path / "out"), good_pins(tmp_path),
                  {"NF_DRY_FAIL": "control_ext_coco_cibhash_final"})
    assert rc == 4 and "control_score_coco" not in log and "--dataset nus" not in log


def test_output_cap(tmp_path):
    rc, log = run(runner_copy(tmp_path, sha(REAL_MAN)), str(tmp_path / "out"), good_pins(tmp_path),
                  {"NF_TEST_CAP_BYTES": "1"})
    assert rc == 17 and "output cap exceeded (kept, not removed)" in log and (tmp_path / "out").exists()


def test_free_disk_refused(tmp_path):
    rc, log = run(runner_copy(tmp_path, sha(REAL_MAN)), str(tmp_path / "out"), good_pins(tmp_path),
                  {"NF_TEST_MIN_FREE": str(10 ** 18)})
    assert rc == 2 and "free disk" in log and not (tmp_path / "out").exists()


def test_cap_knob_cannot_loosen(tmp_path):
    txt = open(RUNNER).read()
    assert 'if [ -n "${NF_TEST_CAP_BYTES:-}" ] && [ "$NF_TEST_CAP_BYTES" -lt "$CAP_BYTES" ]' in txt
    assert 'if [ -n "${NF_TEST_MIN_FREE:-}" ] && [ "$NF_TEST_MIN_FREE" -gt "$MIN_FREE" ]' in txt
