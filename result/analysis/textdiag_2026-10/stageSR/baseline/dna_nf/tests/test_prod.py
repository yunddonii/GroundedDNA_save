"""NF-L1 / NF-L2 regressions (2026-11-29). The REAL production wrapper is never executed here: every wrapper test runs a COPY
whose only changed lines are HERE / CORE / CORE_SHA / SIZE / SIZE_SHA, pointing at stub files in tmp_path. The size check is
the real nf_size_check.sh (it only runs du), with a stub du put first on PATH where a failure is needed."""
import hashlib
import os
import subprocess

import pytest

import nf_common as N

NF_DIR = os.path.dirname(os.path.abspath(N.__file__))
WRAPPER = os.path.join(NF_DIR, "run_nf_prod.sh")
CORE = os.path.join(NF_DIR, "run_nf.sh")
SIZE = os.path.join(NF_DIR, "nf_size_check.sh")
REAL_MAN = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline/dna_nf/manifest/NF_MANIFEST_s42.json"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def wrapper_copy(tmp_path, core_body='echo "STUB CORE RAN"; env | sort; touch "$(dirname "$0")/core_ran"\n', core_sha=None):
    core = tmp_path / "stub_core.sh"
    core.write_text("#!/usr/bin/env bash\n" + core_body)
    size = tmp_path / "stub_size.sh"
    size.write_text("#!/usr/bin/env bash\nexit 0\n")
    repl = {"HERE=": f"HERE={tmp_path}", "CORE=": f"CORE={core}", "CORE_SHA=": f"CORE_SHA={core_sha or sha(str(core))}",
            "SIZE=": f"SIZE={size}", "SIZE_SHA=": f"SIZE_SHA={sha(str(size))}"}
    out = []
    for ln in open(WRAPPER).read().splitlines():
        key = next((k for k in repl if ln.startswith(k)), None)
        out.append(repl[key] if key else ln)
    w = tmp_path / "run_nf_prod_copy.sh"
    w.write_text("\n".join(out) + "\n")
    return str(w), tmp_path / "core_ran"


def run_wrapper(w, env_extra=None, args=()):
    env = {k: v for k, v in os.environ.items() if not k.startswith("NF_") and k != "SR_SRC"}
    env.update(env_extra or {})
    r = subprocess.run(["bash", w, *args], capture_output=True, text=True, env=env, timeout=60)
    return r.returncode, r.stdout + r.stderr


def test_real_wrapper_pins_the_real_core_and_size_check():
    txt = open(WRAPPER).read()
    assert f"CORE_SHA={sha(CORE)}" in txt and f"SIZE_SHA={sha(SIZE)}" in txt
    assert "exec env -i " in txt and 'grep -E \'^(NF_.*|SR_SRC)$\'' in txt


@pytest.mark.parametrize("var", ["NF_DRY", "NF_DRY_FAIL", "NF_PINS", "NF_TEST_CAP_BYTES", "NF_TEST_MIN_FREE", "NF_SRC",
                                 "NF_ANYTHING_NEW", "SR_SRC"])
def test_wrapper_refuses_test_and_redirect_variables(tmp_path, var):
    w, ran = wrapper_copy(tmp_path)
    rc, log = run_wrapper(w, {var: "1"})
    assert rc == 2 and "refuse: test / redirect variables" in log and var in log
    assert not ran.exists() and "STUB CORE RAN" not in log and "control passed" not in log


def test_wrapper_refuses_empty_valued_variable(tmp_path):
    w, ran = wrapper_copy(tmp_path)
    rc, log = run_wrapper(w, {"NF_DRY": ""})
    assert rc == 2 and not ran.exists()


def test_wrapper_refuses_arguments(tmp_path):
    w, ran = wrapper_copy(tmp_path)
    rc, log = run_wrapper(w, args=(str(tmp_path / "other_out"),))
    assert rc == 2 and "no arguments" in log and not ran.exists()


def test_wrapper_refuses_core_sha_mismatch(tmp_path):
    w, ran = wrapper_copy(tmp_path, core_sha="0" * 64)
    rc, log = run_wrapper(w)
    assert rc == 2 and "run_nf.sh sha mismatch" in log and not ran.exists()


def test_wrapper_strips_environment(tmp_path):
    w, ran = wrapper_copy(tmp_path)
    rc, log = run_wrapper(w, {"PYTHONPATH": "/tmp/evil", "FOO_SECRET": "x", "OMP_NUM_THREADS": "64"})
    assert rc == 0 and ran.exists() and "STUB CORE RAN" in log
    core_env = log.split("STUB CORE RAN", 1)[1]
    assert "PYTHONPATH=" not in core_env and "FOO_SECRET=" not in core_env and "OMP_NUM_THREADS=64" not in core_env
    assert "PATH=/usr/bin:/bin" in core_env and "LANG=C.UTF-8" in core_env
    stripped = [ln for ln in log.splitlines() if ln.startswith("[nf-prod] stripped")][0]
    assert "PYTHONPATH" in stripped and "FOO_SECRET" in stripped and "/tmp/evil" not in stripped


# ---------------- NF-L2: size check
def stub_du(tmp_path, body):
    d = tmp_path / "stubbin"
    d.mkdir(exist_ok=True)
    p = d / "du"
    p.write_text("#!/usr/bin/env bash\n" + body)
    p.chmod(0o755)
    return {"PATH": f"{d}:{os.environ['PATH']}"}


def run_size(out, cap, env_extra=None):
    env = {**os.environ, **(env_extra or {})}
    r = subprocess.run(["bash", SIZE, str(out), str(cap)], capture_output=True, text=True, env=env, timeout=60)
    return r.returncode, r.stdout + r.stderr


def make_out(tmp_path):
    o = tmp_path / "out"
    o.mkdir()
    (o / "f.bin").write_bytes(b"x" * 1000)
    return o


@pytest.mark.parametrize("body,why", [("exit 1\n", "du rc=1"), ("exit 0\n", "is not a non-negative integer"),
                                      ("printf 'abc\\t/x\\n'\n", "is not a non-negative integer"),
                                      ("printf -- '-5\\t/x\\n'\n", "is not a non-negative integer"),
                                      ("printf '12 3\\t/x\\n'\n", "is not a non-negative integer")])
def test_size_measurement_failure_is_nonzero_and_keeps_outputs(tmp_path, body, why):
    o = make_out(tmp_path)
    rc, log = run_size(o, 10 ** 12, stub_du(tmp_path, body))
    assert rc == 18 and why in log and "rc=18" in log and (o / "f.bin").exists()


def test_size_within_cap(tmp_path):
    o = make_out(tmp_path)
    rc, log = run_size(o, 10 ** 12)
    assert rc == 0 and "rc=0" in log and "du_rc=0" in log


def test_size_over_cap_kept(tmp_path):
    o = make_out(tmp_path)
    rc, log = run_size(o, 1)
    assert rc == 17 and "output cap exceeded (kept, not removed)" in log and (o / "f.bin").exists()


@pytest.mark.parametrize("cap", ["", "x", "-1"])
def test_size_bad_cap_argument(tmp_path, cap):
    o = make_out(tmp_path)
    rc, log = run_size(o, cap)
    assert rc == 18


def test_core_dry_copy_size_failure_ends_nonzero(tmp_path):
    """the core (dry, on a copy, never the production path) must end with the size-check rc, not 'ok'."""
    txt = open(CORE).read()
    lines = [("MAN_SHA=" + sha(REAL_MAN)) if ln.startswith("MAN_SHA=") else ln for ln in txt.splitlines()]
    core = tmp_path / "run_nf_copy.sh"
    core.write_text("\n".join(lines) + "\n")
    f = tmp_path / "pinned.txt"
    f.write_text("x")
    pins = tmp_path / "PINS_ok.txt"
    pins.write_text(f"{sha(str(f))}  {f}\n")
    env = {**os.environ, "NF_DRY": "1", "NF_PINS": str(pins), **stub_du(tmp_path, "exit 1\n")}
    r = subprocess.run(["bash", str(core), str(tmp_path / "out")], capture_output=True, text=True, env=env, timeout=120)
    log = r.stdout + r.stderr
    assert r.returncode == 18 and "final rc=18 (size check)" in log and "[nf] ok" not in log and (tmp_path / "out").exists()
