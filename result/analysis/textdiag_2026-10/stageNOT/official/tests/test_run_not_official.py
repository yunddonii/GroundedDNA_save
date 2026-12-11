"""(2026-12-03, NOT official) Tests of run_not_official.sh refusals. Nothing runs on real data and no gate reaches a bound file.
The REAL runner (MAN_SHA unfilled): 3 for every invocation (the fill check precedes the usage check). A scratch COPY whose only changes are T= (an empty
scratch dir) and MAN_SHA= (a dummy value; the test asserts the diff): three distinct GPUs required (2), an existing output root (4),
the entry gate failing closed without a manifest (3), and no phase directory created by a refused start.
Run: PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider --basetemp <scratch> official/tests/test_run_not_official.py
"""
import os
import subprocess

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(HERE, "run_not_official.sh")


def run(script, *args):
    return subprocess.run(["bash", script, *args], capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("args", [(), ("bogus",), ("all", "3 4 5"), ("plan",)])
def test_real_runner_unfilled(args):
    p = run(RUN, *args)
    # the MAN_SHA check precedes the case statement: every invocation of the unfilled runner refuses with 3
    assert p.returncode == 3, (p.returncode, p.stdout)
    assert "MAN_SHA not filled" in p.stdout


@pytest.fixture()
def copy(tmp_path):
    t = tmp_path / "T"; t.mkdir()
    lines = open(RUN).read().splitlines(keepends=True); out, ch = [], []
    for l in lines:
        if l.startswith("T="):
            l = f"T={t}\n"; ch.append("T")
        elif l.startswith("MAN_SHA="):
            l = "MAN_SHA=" + "ab" * 32 + "\n"; ch.append("MAN_SHA")
        out.append(l)
    assert ch == ["T", "MAN_SHA"]
    s = tmp_path / "runner_copy.sh"; s.write_text("".join(out))
    diff = subprocess.run(["diff", RUN, str(s)], capture_output=True, text=True).stdout
    assert len([l for l in diff.splitlines() if l[:1] in "<>"]) == 4
    return {"script": str(s), "T": t}


@pytest.mark.parametrize("gpus", ["3 3 4", "3 4", "3 4 5 0"])
def test_copy_needs_three_distinct_gpus(copy, gpus):
    p = run(copy["script"], "all", gpus)
    assert p.returncode == 2 and not (copy["T"] / "out").exists()


def test_copy_existing_output_root(copy):
    (copy["T"] / "out" / "official").mkdir(parents=True)
    p = run(copy["script"], "all", "3 4 5")
    assert p.returncode == 4 and os.listdir(copy["T"] / "out" / "official") == []


def test_copy_gate_fails_closed(copy):
    p = run(copy["script"], "all", "3 4 5")
    assert p.returncode == 3 and "gate" in p.stdout and not (copy["T"] / "out" / "official" / "logs").exists()
    p = run(copy["script"], "plan")
    assert p.returncode == 3


STUB = '''import os, sys
sys.exit(0 if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[1] + ".ok")) else 1)
'''


@pytest.fixture()
def stubbed(copy, tmp_path):
    """The copy's T gets a STUB not_official_verify.py (exit 0 iff T/<mode>.ok exists) and a PINS_NOT.txt over one tmp file; every case
    below stops inside 'static' (entry / PIN / preflight), so no phase tool is ever reached."""
    t = copy["T"]; (t / "not_official_verify.py").write_text(STUB)
    pinned = tmp_path / "pinned.txt"; pinned.write_text("x\n")
    good = subprocess.run(["sha256sum", str(pinned)], capture_output=True, text=True).stdout
    return dict(copy, pinned=pinned, good=good)


def _pins(s, broken):
    (s["T"] / "PINS_NOT.txt").write_text(("0" * 64 + "  " + str(s["pinned"]) + "\n") if broken else s["good"])


@pytest.mark.parametrize("case", ["entry", "pin", "preflight"])
def test_static_gate_conditions(stubbed, case):
    _pins(stubbed, broken=case == "pin")
    if case != "entry":
        (stubbed["T"] / "entry.ok").write_text("")
    p = run(stubbed["script"], "all", "3 4 5")
    want = {"entry": "[not] gate: manifest/files changed", "pin": "[not] gate: PIN broken", "preflight": "[not] preflight FAILED"}[case]
    assert p.returncode == 3 and want in p.stdout, (p.returncode, p.stdout)
    assert not (stubbed["T"] / "out").exists()


def test_plan_preflight_condition(stubbed):
    _pins(stubbed, broken=False); (stubbed["T"] / "entry.ok").write_text("")
    p = run(stubbed["script"], "plan")
    assert p.returncode == 3 and "plan OK" not in p.stdout, (p.returncode, p.stdout)
