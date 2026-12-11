"""(2026-11-25, stage BB D-b; audit 12:36 V1) verify_full.p1_problem: missing / NaN / +-inf / non-numeric / below-threshold values are
refused, normal values accepted. Pure function; no array is read. VERIFY_PATH lets the mutation check run a mutated copy."""
import importlib.util, os

import pytest

REAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "verify_full.py")
spec = importlib.util.spec_from_file_location("vf_under_test", os.environ.get("VERIFY_PATH", REAL)); V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)


@pytest.mark.parametrize("value", ["0.9999996423721313", 0.9999996423721313, "0.999", 1.0, "1.0"])
def test_normal_values_pass(value):
    assert V.p1_problem(value) is None


@pytest.mark.parametrize("value,needle", [
    (None, "missing"), ("nan", "not finite"), (float("nan"), "not finite"), ("inf", "not finite"), (float("inf"), "not finite"),
    ("-inf", "not finite"), ("abc", "not numeric"), ([0.9999], "not numeric"), (True, "not numeric"),
    ("0.9989999", "<"), (0.5, "<"), ("-1", "<"),
])
def test_bad_values_are_refused(value, needle):
    p = V.p1_problem(value)
    assert p is not None and needle in p, (value, p)
