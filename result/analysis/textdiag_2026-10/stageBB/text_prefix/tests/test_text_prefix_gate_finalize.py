"""(2026-11-25, stage BB D-b; audit_BB_Db_design_builderprep B2) Gate and finalisation of the text-prefix builder on a fake source cache:
unrounded gate, non-finite values never absorbed, every check required, .partial + FAILED_REPORT on failure, hard links + new meta only
on success, the source never written, a non-empty out_dir refused, an unexpected source entry refused. No model, no real data."""
import json, math, os, sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _tp_fixtures as FX  # noqa: E402

B = FX.builder()


def _good(n=3):
    st = B.new_stats(); st["t0_pass"] = True
    for bi in range(n):
        B.update_max(st, "p0a_max", bi, "P0a", torch.full((8, 16), 3e-6)); B.update_max(st, "p0b_max", bi, "P0b", torch.full((8, 16), 1e-7))
        B.update_p1(st, bi, torch.full((4,), 0.99995), torch.full((4,), 1e-3), torch.full((4,), 0.99996))
        st["rows_done"] += 1
    st["p0_gtf_max"] = 0.0
    B.note_sentinel(st, {"sequences": 5, "causal_prefix_maxabs": 0.0, "bidirectional_prefix_maxabs": 0.3})
    return st


def test_all_good_passes():
    assert B.gate(_good(), 3) == {"T0_pass": True, "P0_pass": True, "P1_pass": True, "P2_pass": True, "P3_pass": True, "PC_pass": True, "pass": True}


@pytest.mark.parametrize("change,key", [
    (lambda st: st.update(t0_pass=False), "T0_pass"),
    (lambda st: st.update(p0a_max=2e-4), "P0_pass"),
    (lambda st: st.update(p0b_max=None), "P0_pass"),
    (lambda st: st.update(p1_min=0.9989), "P1_pass"),
    (lambda st: st.update(p1_n=8), "P1_pass"),                      # a batch's cosines never counted
    (lambda st: st.update(rows_done=2), "P3_pass"),
    (lambda st: st.update(order_ok=False), "P3_pass"),
    (lambda st: st.update(sentinel={"sequences": 5, "causal_prefix_maxabs": 0.2, "bidirectional_prefix_maxabs": 0.3}), "PC_pass"),
    (lambda st: st.update(nonfinite=["batch 0: x"]), "P2_pass"),
    (lambda st: st.update(p0_gtf_max=None), "P0_pass"),                  # G1: the get_text_features comparison never recorded
    (lambda st: st.update(p0_gtf_max=2e-4), "P0_pass"),                  # G1: get_text_features differs from the reference
])
def test_each_check_is_required(change, key):
    st = _good(); change(st); v = B.gate(st, 3)
    assert v[key] is False and v["pass"] is False


@pytest.mark.parametrize("reading", [
    {"bidirectional_prefix_maxabs": float("inf")}, {"bidirectional_prefix_maxabs": float("-inf")},
    {"bidirectional_prefix_maxabs": float("nan")}, {"causal_prefix_maxabs": float("nan")}, {"causal_prefix_maxabs": float("-inf")},
    {"bidirectional_prefix_maxabs": None}, {"causal_prefix_maxabs": "0.0"}, {"sequences": 0}, {"sequences": 2.0},
])
def test_sentinel_readings_must_be_present_and_finite(reading):
    """G2 (supervision fixture BB_textprefix_gate_fixture_20261125: +inf in bidirectional_prefix_maxabs passed every gate)."""
    s = {"sequences": 5, "causal_prefix_maxabs": 0.0, "bidirectional_prefix_maxabs": 0.3}; s.update(reading)
    st = _good(); st["sentinel"] = s
    v = B.gate(st, 3); assert v["PC_pass"] is False and v["pass"] is False                     # the gate alone refuses it


@pytest.mark.parametrize("key,val", [("bidirectional_prefix_maxabs", float("inf")), ("causal_prefix_maxabs", float("nan")),
                                     ("bidirectional_prefix_maxabs", None), ("mask_none_is_causal_true_prefix_maxabs", float("nan"))])
def test_note_sentinel_records_nonfinite_readings(key, val):
    st = _good(); st["nonfinite"] = []
    s = {"sequences": 5, "causal_prefix_maxabs": 0.0, "bidirectional_prefix_maxabs": 0.3, "mask_none_is_causal_true_prefix_maxabs": 0.0}; s[key] = val
    B.note_sentinel(st, s)
    assert any(key in x for x in st["nonfinite"]) and B.gate(st, 3)["P2_pass"] is False


def test_gate_reads_unrounded_values():
    st = _good(); st["p1_min"] = 0.9989996                              # rounds to .999 at six decimals
    assert B.gate(st, 3)["P1_pass"] is False


def test_nonfinite_is_recorded_and_never_absorbed():
    st = _good(2)
    cos = torch.full((4,), 0.99995); cos[1] = float("nan")
    B.update_p1(st, 2, cos, torch.full((4,), 1e-3), torch.full((4,), 0.99996)); st["rows_done"] += 1
    assert st["p1_n"] == 8 and math.isfinite(st["p1_min"])              # the NaN batch never entered the minimum or the count
    d = torch.zeros(8, 16); d[0, 0] = float("inf"); B.update_max(st, "p0a_max", 2, "P0a", d)
    assert st["p0a_max"] < 1e-5
    v = B.gate(st, 3); assert v["P2_pass"] is False and v["pass"] is False and len(st["nonfinite"]) == 2


def _partials(out, n):
    arrs = B.open_partials(str(out), n)
    for f, m in arrs.items():
        m[:] = 1; m.flush()
    return arrs


def test_failure_keeps_partials_and_writes_no_meta(tmp_path):
    src, _ = FX.fake_tree(tmp_path); out = tmp_path / "out"; out.mkdir()
    before = {f: FX.sha(os.path.join(src, f)) for f in os.listdir(src)}
    _partials(out, 4); called = []
    st = _good(); st["p1_min"] = 0.5
    done = B.finalize_or_fail(str(out), B.gate(st, 3), {"x": 1}, lambda: called.append(1))
    assert done is False and called == [] and not (out / "meta.json").exists()
    assert (out / "FAILED_REPORT.json").exists() and json.load(open(out / "FAILED_REPORT.json"))["status"] == "FAILED"
    assert all((out / (f + ".partial")).exists() and not (out / f).exists() for f in B.ARRAYS)
    assert before == {f: FX.sha(os.path.join(src, f)) for f in os.listdir(src)}


def test_success_renames_links_and_writes_meta(tmp_path):
    src, _ = FX.fake_tree(tmp_path); out = tmp_path / "out"; out.mkdir()
    src_meta = json.load(open(os.path.join(src, "meta.json"))); before = {f: FX.sha(os.path.join(src, f)) for f in os.listdir(src)}
    _partials(out, 4)
    rep = {"verdict": "ok"}
    done = B.finalize_or_fail(str(out), B.gate(_good(), 3), rep, lambda: B.finish_full(str(out), src, src_meta, rep, "f" * 64))
    assert done is True and not any(f.endswith(".partial") for f in os.listdir(out))
    for f in B.ARRAYS:
        dt, shp = B.ARRAYS[f]; a = np.load(out / f); assert a.dtype == dt and a.shape == (4,) + shp
    meta = json.load(open(out / "meta.json"))
    assert meta["text_input"] == "clip_text_prefix_l10" and meta["text_positive_controls_pass"] is True
    assert meta["visual_input"] == "clip_prefix_l10" and meta["positive_controls_pass"] is True            # the visual meta is carried
    assert meta["text_prefix"]["storage_length"] == 16 and meta["text_prefix"]["tokenizer_contract"]["max_length"] == 64
    linked = meta["text_prefix_hard_links_from_source"]
    assert sorted(linked) == sorted(f for f in os.listdir(src) if f != "meta.json")
    for f in linked:
        assert os.stat(out / f).st_ino == os.stat(os.path.join(src, f)).st_ino
    assert before == {f: FX.sha(os.path.join(src, f)) for f in os.listdir(src)}                           # the source is never written


def test_non_empty_out_dir_is_refused(tmp_path):
    src, _ = FX.fake_tree(tmp_path); out = tmp_path / "out"; out.mkdir(); (out / "x").write_text("1")
    with pytest.raises(SystemExit, match="not empty"):
        B.prepare_out_dir(str(out), src, 10, margin=0)


def test_missing_out_dir_argument_is_refused(tmp_path):
    src, _ = FX.fake_tree(tmp_path)
    with pytest.raises(SystemExit, match="required"):
        B.prepare_out_dir(None, src, 10, margin=0)


@pytest.mark.parametrize("entry", ["text_prefix_l10.f16.npy.partial", "FAILED_REPORT.json", "text_prefix_eos.i16.npy", "subdir"])
def test_unexpected_source_entry_is_refused(tmp_path, entry):
    src, _ = FX.fake_tree(tmp_path)
    if entry == "subdir":
        os.mkdir(os.path.join(src, entry))
    else:
        open(os.path.join(src, entry), "w").write("x")
    with pytest.raises(RuntimeError, match="unexpected entry"):
        B.source_files(src)
