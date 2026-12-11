"""(2026-11-25, stage BB; supervision prefix review P1-P2) Fixture tests of the prefix builder's gate and finalisation.
The module is loaded from BUILDER_PATH (default: the real stageBB/build_prefix_cache.py) so that mutated copies can be run by
stageBB/tests/mutants_prefix_gate.py. Pure functions only; no model, no image, no GPU."""
import importlib.util, json, math, os

import numpy as np
import pytest
import torch

REAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build_prefix_cache.py")
PATH = os.environ.get("BUILDER_PATH", REAL)


def _mod():
    spec = importlib.util.spec_from_file_location("bpc_under_test", PATH); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


B = _mod()


def _good_stats(n_batches=6, rows_per=4):
    st = B.new_stats(); st["p0_dense_max"] = 1e-6
    for bi in range(n_batches):
        for v in B.VIEWS:
            B.update_view(st, bi, v, torch.full((rows_per, 196), 0.99999), torch.full((rows_per, 196), 0.99998), torch.full((rows_per,), 0.99997))
        st["rows_done"] += rows_per
    return st


def test_all_good_passes():
    st = _good_stats(); v = B.gate(st, 24)
    assert v == {"P0_pass": True, "P1_pass": True, "P2_pass": True, "P3_pass": True, "pass": True}


def test_late_batch_nan_fails_and_is_not_absorbed():
    st = _good_stats(5)
    bad = torch.full((4, 196), 0.99999); bad[2, 17] = float("nan")
    B.update_view(st, 5, "_aug1", bad, torch.full((4, 196), 0.99999), torch.full((4,), 0.99999)); st["rows_done"] += 4
    assert math.isfinite(st["views"]["_aug1"]["res_min"])               # the NaN never entered the running minimum
    # Python's min(a, nan) returns a, so the minimum alone cannot show absorption: the running sum and token count must also
    # exclude the non-finite batch
    assert math.isfinite(st["views"]["_aug1"]["res_sum"]) and st["views"]["_aug1"]["n_tok"] == 5 * 4 * 196
    assert any("batch 5" in x for x in st["nonfinite"])
    v = B.gate(st, 24)
    assert v["P2_pass"] is False and v["pass"] is False


def test_late_batch_inf_in_stored_prefix_fails():
    st = _good_stats(5)
    assert B.note_finite(st, 5, "stored prefix (fp16)", torch.tensor([1.0, float("inf")], dtype=torch.float16)) is False
    st["rows_done"] += 4
    assert B.gate(st, 24)["pass"] is False


def test_just_below_threshold_unrounded_fails():
    st = _good_stats(3)
    B.update_view(st, 3, "", torch.full((4, 196), 0.99999), torch.tensor([[0.9989996] + [0.99999] * 195] * 4), torch.full((4,), 0.99999))
    st["rows_done"] += 4
    assert round(st["views"][""]["den_min"], 6) == 0.999                 # a rounded gate would have passed
    v = B.gate(st, 16)
    assert v["P1_pass"] is False and v["pass"] is False
    rep = B.report_view(st["views"][""])
    assert rep["dense_min_cos_unrounded_repr"].startswith("0.998999")


def test_missing_p0_dense_or_rows_fail():
    st = _good_stats(); st["p0_dense_max"] = None
    assert B.gate(st, 24)["P0_pass"] is False
    st = _good_stats()
    assert B.gate(st, 25)["P3_pass"] is False
    st = _good_stats(); st["decode_failures"] = 1
    assert B.gate(st, 24)["P3_pass"] is False


def _partials(d):
    for v in B.VIEWS:
        np.save(os.path.join(d, f"visual_prefix_l10{v}.f16.npy.partial"), np.zeros((2, 197, 768), np.float16))
        os.replace(os.path.join(d, f"visual_prefix_l10{v}.f16.npy.partial.npy"), os.path.join(d, f"visual_prefix_l10{v}.f16.npy.partial"))


def test_failed_build_is_not_finalised(tmp_path):
    d = str(tmp_path); _partials(d); called = []
    ok = B.finalize_or_fail(d, {"pass": False, "P1_pass": False}, {"x": 1}, lambda: called.append(1))
    assert ok is False and not called
    names = sorted(os.listdir(d))
    assert "meta.json" not in names and "FAILED_REPORT.json" in names
    assert not any(n.endswith(".f16.npy") for n in names)                # no final array
    assert sum(n.endswith(".partial") for n in names) == 3                 # partials kept
    assert json.load(open(os.path.join(d, "FAILED_REPORT.json")))["status"] == "FAILED"


def test_passing_build_is_finalised(tmp_path):
    d = str(tmp_path); _partials(d); called = []
    ok = B.finalize_or_fail(d, {"pass": True}, {"x": 1}, lambda: called.append(1))
    assert ok is True and called == [1]
    names = sorted(os.listdir(d))
    assert sum(n.endswith(".f16.npy") for n in names) == 3 and not any(n.endswith(".partial") for n in names)
    assert "FAILED_REPORT.json" not in names
