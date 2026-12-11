"""VB2D0 D3 wrapper tests (synthetic; the pinned d3_shift.py and the stored D3 result are only read)."""
import copy
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import vb2d0_d3 as W  # noqa: E402
import vb2d0_d3_manifest as MB  # noqa: E402


@pytest.fixture(scope="module")
def D():
    return W.load_tool()


def test_vb2d0_arm_is_the_vb2_rule(D):
    assert D.ARM_EXPECT["VB2D0"] == D.ARM_EXPECT["VB2"] and D.ARM_PARTS["VB2D0"] == ("vision",)
    assert D.ARM_EXPECT["VB2D0"] is not D.ARM_EXPECT["VB2"]


def test_load_tool_refuses_another_tool(tmp_path):
    p = tmp_path / "d3_shift.py"; p.write_text("x = 1\n")
    with pytest.raises(SystemExit):
        W.load_tool(str(p))


def _args(**kw):
    a = {"clip_vision_suffix": "True", "train_clip_vision_blocks": "10,11", "clip_text_suffix": "False", "train_clip_text_blocks": "",
         "weight_decay": "0.0"}
    a.update(kw)
    return a


def test_check_arm_args_vb2d0(D):
    D.check_arm_args("VB2D0", _args())
    with pytest.raises(D.D3Error):
        D.check_arm_args("VB2D0", _args(clip_text_suffix="True", train_clip_text_blocks="10,11"))
    with pytest.raises(D.D3Error):
        D.check_arm_args("VB2D0", _args(train_clip_vision_blocks=""))


@pytest.fixture(scope="module")
def stored():
    return json.load(open(W.STORED))


def run_like(stored):
    return {"rows": copy.deepcopy([r for r in stored["rows"] if r["arm"] in ("FZ", "VB2")])}


def test_reproduction_gate_pass_on_identical_rows(stored):
    probs, n, exact = W.reproduction_gate(run_like(stored), stored)
    assert probs == [] and n == 13 and exact is True


def _first_float(parts):
    agg = parts["vision"]["aggregates"]
    k = next(iter(agg)) if isinstance(agg, dict) else 0
    return agg, k


def test_reproduction_gate_tolerates_a_last_bit_difference_but_reports_inexact(stored):
    res = run_like(stored)
    r = [x for x in res["rows"] if x["arm"] == "VB2"][0]
    row = r["parts"]["vision"]["per_tensor"][0]
    key = next(k for k, v in row.items() if isinstance(v, float) and v != 0)
    row[key] = row[key] * (1 + 1e-14)
    probs, _, exact = W.reproduction_gate(res, stored)
    assert probs == [] and exact is False


def test_reproduction_gate_refuses_a_real_difference(stored):
    res = run_like(stored)
    r = [x for x in res["rows"] if x["arm"] == "VB2"][3]
    row = r["parts"]["vision"]["per_tensor"][0]
    key = next(k for k, v in row.items() if isinstance(v, float) and v != 0)
    row[key] = row[key] * (1 + 1e-9)
    probs, _, _ = W.reproduction_gate(res, stored)
    assert probs and r["label"] in probs[0]


def test_reproduction_gate_refuses_a_missing_row_and_another_checkpoint(stored):
    res = run_like(stored)
    res["rows"] = [x for x in res["rows"] if x["label"] != "VB2/mscoco/e044"]
    assert any("labels differ" in p for p in W.reproduction_gate(res, stored)[0])
    res2 = run_like(stored)
    [x for x in res2["rows"] if x["arm"] == "VB2"][0]["ckpt_sha256"] = "0" * 64
    assert any("checkpoint sha differs" in p for p in W.reproduction_gate(res2, stored)[0])


def test_reproduction_gate_refuses_no_vb2_rows(stored):
    assert W.reproduction_gate({"rows": []}, stored)[0]


def test_close_types():
    out = []
    W._close({"a": 1, "b": [1.0, "x"]}, {"a": 1, "b": [1.0, "x"]}, "r", out)
    assert out == []
    W._close({"a": 1}, {"a": 1.0}, "r", out)
    assert out


def test_manifest_builder_rows(monkeypatch):
    assert MB.ENDPOINT_ONLY == {"FZ"} and [r[0] for r in MB.RUNS][:3] == ["FZ", "FZ", "FZ"]
    assert {r[0] for r in MB.RUNS} == {"FZ", "VB2", "VB2D0"} and len(MB.RUNS) == 9
    assert MB.D0_OUT.endswith("stageBB/d0/out")


def test_runner_wiring():
    s = open(os.path.join(HERE, "run_vb2d0_d3.sh")).read()
    assert "vb2d0_d3.py run --manifest $MAN" in s and "STORED_SHA=d697e5e0" in s and "--threads 8" in s and "OMP_NUM_THREADS=8" in s
