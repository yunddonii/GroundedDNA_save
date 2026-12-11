"""pytest wrapper for tests/test_make_d3_pins.sh (so the mutation battery sees a mutated PIN builder as a named test failure)."""
import os
import subprocess


def test_make_d3_pins_synthetic(tmp_path):
    here = os.path.dirname(os.path.abspath(__file__))
    p = subprocess.run(["bash", os.path.join(here, "test_make_d3_pins.sh"), str(tmp_path / "x")], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0 and "FAIL" not in p.stdout, p.stdout[-2000:]
