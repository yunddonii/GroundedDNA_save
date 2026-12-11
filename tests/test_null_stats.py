"""(2026-11-19, R6; supervision audit_R6_code_launch item 2) stageV8/null_stats.summarize: zero activity is a valid, finite reading
('inactive'), while a numerical error (NaN / inf / negative / wrong shape / wrong row count) is INVALID, never 'active'."""
import importlib.util

import numpy as np
import pytest

_P = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/null_stats.py"
_s = importlib.util.spec_from_file_location("null_stats_r6", _P); NS = importlib.util.module_from_spec(_s); _s.loader.exec_module(NS)


def _plans(R=5, N=6, null=0.0, seed=0):
    g = np.random.default_rng(seed)
    return g.random((R, N, 4)), np.full((R, N), null)


def test_zero_null_is_inactive_and_finite():
    l, n = _plans()
    out = NS.summarize(l, n, 5)
    assert out["null_share"]["mean"] == 0.0 and out["null_share"]["frac_images_zero"] == 1.0
    assert out["mechanism"].startswith("inactive")
    assert np.allclose(out["local_share_of_total_per_axis"], out["local_share_renormalised_per_axis"])


def test_active_and_degenerate_readings():
    l, n = _plans(null=0.05)
    assert NS.summarize(l, n, 5)["mechanism"] == "active"
    l2, n2 = _plans(null=5.0)
    assert NS.summarize(l2, n2, 5)["mechanism"].startswith("degenerate")
    l3, n3 = _plans(null=0.05); l3[:, :, 2] = 0.0                       # an empty axis -> near-empty rate .25 > .05
    out = NS.summarize(l3, n3, 5)
    assert out["mechanism"].startswith("degenerate") and out["near_empty_local_rate_per_axis"][2] == 1.0


@pytest.mark.parametrize("bad", ["nan_local", "inf_null", "neg", "rows", "shape", "zero_total"])
def test_numerical_errors_are_invalid(bad):
    l, n = _plans(null=0.05); rows = 5
    if bad == "nan_local":
        l[0, 0, 0] = np.nan
    elif bad == "inf_null":
        n[1, 2] = np.inf
    elif bad == "neg":
        n[0, 0] = -0.1
    elif bad == "rows":
        rows = 6
    elif bad == "shape":
        l = l[..., :3]
    elif bad == "zero_total":
        l[0] = 0.0; n[0] = 0.0
    with pytest.raises(NS.Invalid):
        NS.summarize(l, n, rows)
