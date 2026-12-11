"""(2026-11-29, supervision 0d CURB-GPU-QUERY-TIMEOUT-EVIDENCE) supplement to tests/test_t2ct_curb.py (that file is NOT changed: it is
the battery run 2 target). The main file's static check accepts gpufree() when ANY of its first lines has a timeout, so the UUID query's
timeout hid a removed timeout on the compute-apps query. Here a fake `timeout` first on PATH records every argv and returns 124 at once,
only when a fixture flag asks for it, for the exact `nvidia-smi --query-compute-apps=gpu_uuid` call; every other call is handed to the real
timeout. The fake nvidia-smi stays a fast stub, so no real device is queried. Uses the main file's rig (synthetic references)."""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_t2ct_curb import _stub, go, nothing_dispatched, out, rig  # noqa: E402,F401  (rig is a fixture)

REAL_TIMEOUT = shutil.which("timeout")
APPS = "nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader"


def _fake_timeout(rig):
    fix = rig["FIX"]
    _stub(rig["BIN"] / "timeout", f'''printf '%s\\n' "$*" >> {fix}/timeout_trace.txt
args=("$@"); i=0
while [ $i -lt ${{#args[@]}} ]; do
  case "${{args[$i]}}" in
    --kill-after=*|--signal=*|--preserve-status|--foreground|-v|--verbose) i=$((i + 1)) ;;
    -k|-s) i=$((i + 2)) ;;
    *) break ;;
  esac
done
cmd=("${{args[@]:$((i + 1))}}")
if [ -e {fix}/force_apps_timeout ] && [ "${{cmd[0]:-}}" = nvidia-smi ] && printf '%s\\n' "${{cmd[@]}}" | grep -qx -- --query-compute-apps=gpu_uuid; then
  echo "FORCED-124 ${{args[$i]}} ${{cmd[*]}}" >> {fix}/timeout_trace.txt; exit 124
fi
exec {REAL_TIMEOUT} "$@"
''')
    assert REAL_TIMEOUT and not REAL_TIMEOUT.startswith(str(rig["BIN"]))


def _trace(rig):
    p = rig["FIX"] / "timeout_trace.txt"
    return p.read_text().splitlines() if p.exists() else []


def test_compute_apps_query_timeout_is_refused(rig):
    _fake_timeout(rig)
    (rig["FIX"] / "force_apps_timeout").write_text("1")
    rc, log = go(rig)
    tr = _trace(rig)
    assert f"60 {APPS}" in tr, "TRACE: the compute-apps query was not called under 'timeout 60'"
    assert any(x.startswith("FORCED-124 60 nvidia-smi --query-compute-apps=gpu_uuid") for x in tr), "TRACE: the forced 124 was not taken"
    assert rc == 7 and "GPU query failed" in log, (rc, log[-1500:])
    assert nothing_dispatched(rig) and not any(rig["R"].iterdir()) and not (out(rig) / "CURB_OK.json").exists()


def test_compute_apps_query_under_the_fake_timeout_passes(rig):
    _fake_timeout(rig)
    rc, log = go(rig)
    tr = _trace(rig)
    assert f"60 {APPS}" in tr and not any(x.startswith("FORCED-124") for x in tr), tr[-20:]
    assert rc == 0 and "curb ok" in log and (out(rig) / "CURB_OK.json").exists(), (rc, log[-1500:])
