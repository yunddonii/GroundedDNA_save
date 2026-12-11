"""(2026-11-29, supervision 68 G1-LOCAL-CMD-WRITE) tests for tmux_local_run.sh v2. A stub `tmux` first on PATH records every call
and runs the session command synchronously (so the record is complete when the wrapper returns); stub `cat` simulates an empty or a
partial write. One test uses the real tmux with a unique session name. Everything is written under tmp_path."""
import os
import subprocess
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(HERE, "tmux_local_run.sh")


def _stub(p, body):
    p.write_text("#!/usr/bin/env bash\n" + body)
    p.chmod(0o755)


def rig(tmp_path, tmux_fail=False, cat_mode=None):
    b = tmp_path / "bin"
    b.mkdir(parents=True)
    calls = tmp_path / "tmux_calls.txt"
    _stub(b / "tmux", f'''echo "$1" >> {calls}
case "$1" in
  has-session) exit 1 ;;
  new-session) {"exit 1" if tmux_fail else 'cmd="${@: -1}"; bash -c "$cmd"; exit 0'} ;;
esac
''')
    if cat_mode == "empty":
        _stub(b / "cat", "/bin/cat > /dev/null; exit 0\n")
    elif cat_mode == "partial":
        _stub(b / "cat", "head -c 20; exit 0\n")
    sd = tmp_path / "state"
    sd.mkdir()
    return b, sd, calls


def run(b, sd, name, *cmd):
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "GDNA_TMUX_STATE_DIR": str(sd)}
    r = subprocess.run(["bash", W, name, *cmd], capture_output=True, text=True, timeout=120, env=env)
    return r.returncode, r.stdout + r.stderr


def new_session_calls(calls):
    return [ln for ln in calls.read_text().splitlines()] .count("new-session") if calls.exists() else 0


def test_child_rc0_and_rc3_are_recorded(tmp_path):
    b, sd, calls = rig(tmp_path)
    rc, log = run(b, sd, "ok0", "bash", "-c", "echo hello; exit 0")
    assert rc == 0 and "STARTED" in log
    assert (sd / "ok0.status").read_text().startswith("rc=0\n") and "TMUX_RUN_RC=0" in (sd / "ok0.log").read_text()
    rc, log = run(b, sd, "ok3", "bash", "-c", "exit 3")
    assert rc == 0 and (sd / "ok3.status").read_text().startswith("rc=3\n")
    cmdf = (sd / "ok3.cmd").read_text()
    assert cmdf.startswith("#!/usr/bin/env bash\nset -uo pipefail\n") and "exit\\ 3" in cmdf
    assert new_session_calls(calls) == 2 and not [p for p in os.listdir(sd) if p.startswith(".")]


def test_existing_records_are_refused_without_tmux(tmp_path):
    for x in ("cmd", "log", "status"):
        b, sd, calls = rig(tmp_path / x)
        (sd / f"r.{x}").write_text("old\n")
        rc, log = run(b, sd, "r", "true")
        assert rc == 4 and "exists" in log and new_session_calls(calls) == 0 and (sd / f"r.{x}").read_text() == "old\n"


def test_empty_and_partial_writes_are_refused_before_tmux(tmp_path):
    for mode in ("empty", "partial"):
        b, sd, calls = rig(tmp_path / mode, cat_mode=mode)
        rc, log = run(b, sd, "w", "bash", "-c", "echo should-not-run; exit 0")
        assert rc == 3 and "verification failed" in log, (mode, log)
        assert new_session_calls(calls) == 0 and "STARTED" not in log
        assert not (sd / "w.cmd").exists() and not [p for p in os.listdir(sd) if p.startswith(".")]


def test_unwritable_or_missing_state_dir_is_refused(tmp_path):
    b, sd, calls = rig(tmp_path)
    sd.chmod(0o555)
    try:
        rc, log = run(b, sd, "ro", "true")
    finally:
        sd.chmod(0o755)
    assert rc == 3 and new_session_calls(calls) == 0
    rc, log = run(b, tmp_path / "nope", "x", "true")
    assert rc == 3 and new_session_calls(calls) == 0


def test_tmux_failure_gives_no_started(tmp_path):
    b, sd, calls = rig(tmp_path, tmux_fail=True)
    rc, log = run(b, sd, "tf", "true")
    assert rc == 5 and "STARTED" not in log and (sd / "tf.cmd").exists()


def test_real_tmux_path(tmp_path):
    sd = tmp_path / "state"
    sd.mkdir()
    name = f"t2ct_wrapper_test_{os.getpid()}_{int(time.time())}"
    env = {**os.environ, "GDNA_TMUX_STATE_DIR": str(sd)}
    r = subprocess.run(["bash", W, name, "bash", "-c", "echo real; exit 3"], capture_output=True, text=True, timeout=60, env=env)
    assert r.returncode == 0 and "STARTED" in r.stdout, r.stdout + r.stderr
    for _ in range(60):
        if (sd / f"{name}.status").exists() and (sd / f"{name}.status").read_text().count("\n") >= 3:
            break
        time.sleep(0.5)
    assert (sd / f"{name}.status").read_text().startswith("rc=3\n")
    assert "real" in (sd / f"{name}.log").read_text()
