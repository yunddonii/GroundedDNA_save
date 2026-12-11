"""(2026-11-29, supervision a2 CURB-DF-STATUS-TEST) supplement to tests/test_t2ct_curb.py (that file is NOT changed: it is the battery
run 2 target). The df stub of the main rig always exits 0, so the runner's df-status check was not distinguishable there. Here df prints a
SUFFICIENT number and exits 9 (the runner must refuse with rc 6, 'df failed', no trainer call, no CURB_OK), with the same number and exit 0
as the positive control. Uses the main file's rig (synthetic references, stub trainer / nvidia-smi / df; nothing real is touched)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_t2ct_curb import _stub, go, nothing_dispatched, out, rig  # noqa: E402,F401  (rig is a fixture)


def test_df_nonzero_with_a_sufficient_number_is_refused(rig):
    _stub(rig["BIN"] / "df", "echo Avail; echo 200000000; exit 9\n")
    rc, log = go(rig)
    assert rc == 6 and "df failed (rc 9)" in log, (rc, log[-1500:])
    assert nothing_dispatched(rig) and not (out(rig) / "CURB_OK.json").exists()


def test_df_zero_with_the_same_number_passes_the_floor(rig):
    _stub(rig["BIN"] / "df", "echo Avail; echo 200000000; exit 0\n")
    rc, log = go(rig)
    assert rc == 0 and "curb ok" in log and (out(rig) / "CURB_OK.json").exists(), (rc, log[-1500:])
