"""VB2D0 D3 wrapper tests (synthetic; the pinned d3_shift.py and the stored D3 result are only read). Revised after supervision
9947109a D1 / D3: the 9 fixed endpoints only, the 3-row VB2 reproduction, the completion gate."""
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
    """a run result made of the stored FZ endpoint rows, the 3 stored VB2 endpoint rows and 3 VB2D0 rows (copies of VB2 relabelled)."""
    keep = [copy.deepcopy(r) for r in stored["rows"] if r["arm"] in ("FZ", "VB2") and int(r["epoch"]) == W.ENDPOINTS[r["dataset"]]]
    v = []
    for r in keep:
        if r["arm"] == "VB2":
            x = copy.deepcopy(r); x["arm"] = "VB2D0"; x["label"] = x["label"].replace("VB2/", "VB2D0/")
            x["context"] = dict(x["context"], weight_decay="0.0"); v.append(x)
    fz = [r["label"] for r in keep if r["arm"] == "FZ"]
    return {"rows": keep + v, "controls": {"fz_negative": {"rows": fz, "all_exactly_zero": True}}}


def test_stored_result_has_the_three_vb2_endpoints(stored):
    assert {r["label"] for r in stored["rows"] if r["arm"] == "VB2"} >= W.VB2_ENDPOINT_LABELS
    assert sorted(r["label"] for r in run_like(stored)["rows"] if r["arm"] == "FZ") == ["FZ/flickr25k/e009", "FZ/mscoco/e044", "FZ/nuswide/e009"]


def test_reproduction_gate_pass_on_the_three_endpoints(stored):
    probs, n, exact = W.reproduction_gate(run_like(stored), stored)
    assert probs == [] and n == 3 and exact is True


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
    r = [x for x in res["rows"] if x["arm"] == "VB2"][2]
    row = r["parts"]["vision"]["per_tensor"][0]
    key = next(k for k, v in row.items() if isinstance(v, float) and v != 0)
    row[key] = row[key] * (1 + 1e-9)
    probs, _, _ = W.reproduction_gate(res, stored)
    assert probs and r["label"] in probs[0]


def test_reproduction_gate_refuses_a_missing_or_extra_vb2_row_and_another_checkpoint(stored):
    res = run_like(stored)
    res["rows"] = [x for x in res["rows"] if x["label"] != "VB2/mscoco/e044"]
    assert any("labels differ" in p for p in W.reproduction_gate(res, stored)[0])
    res2 = run_like(stored)
    extra = copy.deepcopy([x for x in stored["rows"] if x["label"] == "VB2/mscoco/e019"][0])
    res2["rows"].append(extra)
    assert any("labels differ" in p for p in W.reproduction_gate(res2, stored)[0])
    res3 = run_like(stored)
    [x for x in res3["rows"] if x["arm"] == "VB2"][0]["ckpt_sha256"] = "0" * 64
    assert any("checkpoint sha differs" in p for p in W.reproduction_gate(res3, stored)[0])


def test_reproduction_gate_refuses_no_vb2_rows(stored):
    assert W.reproduction_gate({"rows": []}, stored)[0]


def test_completion_gate_pass(stored):
    res = run_like(stored)
    assert W.completion_gate(res, W.reproduction_gate(res, stored)[0]) == []


def _cg(res, stored):
    return W.completion_gate(res, W.reproduction_gate(res, stored)[0])


def test_completion_gate_refuses_vb2d0_missing(stored):
    res = run_like(stored); res["rows"] = [x for x in res["rows"] if x["arm"] != "VB2D0"]
    p = _cg(res, stored)
    assert any("not exactly the 9" in x for x in p) and any("VB2D0 endpoint rows" in x for x in p)


def test_completion_gate_refuses_a_duplicate(stored):
    res = run_like(stored); res["rows"].append(copy.deepcopy([x for x in res["rows"] if x["arm"] == "VB2D0"][0]))
    assert any("duplicate" in x for x in _cg(res, stored))


def test_completion_gate_refuses_an_extra_epoch_or_dataset(stored):
    res = run_like(stored); x = copy.deepcopy([r for r in res["rows"] if r["arm"] == "VB2D0"][0]); x["epoch"] = 4; res["rows"].append(x)
    assert any("extra" in m and "4)" in m for m in _cg(res, stored))
    res2 = run_like(stored); y = copy.deepcopy([r for r in res2["rows"] if r["arm"] == "VB2D0"][0]); y["dataset"] = "cifar10"; res2["rows"].append(y)
    assert any("not exactly the 9" in m for m in _cg(res2, stored))


def test_completion_gate_refuses_a_missing_fz_control(stored):
    res = run_like(stored); res["controls"]["fz_negative"]["all_exactly_zero"] = False
    assert any("FZ negative control" in x for x in _cg(res, stored))
    res2 = run_like(stored); res2["controls"]["fz_negative"]["rows"] = res2["controls"]["fz_negative"]["rows"][:2]
    assert any("FZ negative control" in x for x in _cg(res2, stored))


def test_completion_gate_refuses_a_failed_reproduction(stored):
    res = run_like(stored)
    assert any("reproduction gate failed" in x for x in W.completion_gate(res, ["x"]))


def test_completion_gate_refuses_non_finite_vb2d0(stored):
    res = run_like(stored)
    r = [x for x in res["rows"] if x["arm"] == "VB2D0"][0]
    r["parts"]["vision"]["per_tensor"][0]["rel"] = float("nan")
    assert any("non-finite" in x for x in _cg(res, stored))


def test_manifest_lists_only_the_nine_endpoints_and_never_reads_other_checkpoints(tmp_path, monkeypatch):
    import hashlib
    R = tmp_path / "result"; R.mkdir(); so = tmp_path / "stageBB_out"; d0 = tmp_path / "d0_out"
    runs = []
    for arm in ("FZ", "VB2", "VB2D0"):
        for ds, stop in MB.EXPECTED_ENDPOINT.items():
            name = f"261127+{ds}_setting1_td1_x{arm}_{ds}_s42+bs+64+e+60+proj_lr+0.001"; rd = R / name
            for e in sorted({4, stop}):
                d = rd / "epoch_ckpt" / f"e{e:03d}"; d.mkdir(parents=True)
                ck = d / "model_state_dict.pth"; ck.write_bytes(f"{arm}{ds}{e}".encode())
                rec = hashlib.sha256(ck.read_bytes()).hexdigest() if e == stop else "0" * 64     # a non-endpoint record that would fail if read
                json.dump({"checkpoint_sha256": rec, "checkpoint_epoch_zero_based": e}, open(str(ck) + ".runtime.json", "w"))
                (d / "args.txt").write_text("a----1\n")
            (rd / "args.txt").write_text(f"stop_after_epoch----{stop}\nsiglip2_feature_cache_dir----/c/{ds}\n")
            tag = name.split("_setting1_")[1].split("+bs+")[0]
            cdir = (d0 if arm == "VB2D0" else so) / arm / "run"; cdir.mkdir(parents=True, exist_ok=True)
            with open(cdir / "cells.txt", "a") as f:
                f.write(f"0|{tag}\n")
            runs.append((arm, ds, name))
    monkeypatch.setattr(MB, "RESULT", str(R)); monkeypatch.setattr(MB, "STAGEBB_OUT", str(so)); monkeypatch.setattr(MB, "D0_OUT", str(d0))
    monkeypatch.setattr(MB, "RUNS", runs)
    m = MB.build()
    keys = sorted((r["arm"], r["dataset"], r["epoch"]) for r in m["rows"])
    assert keys == sorted(MB.EXPECTED_KEYS) and len(m["rows"]) == 9 and all(r["role"] == "endpoint" for r in m["rows"])
    monkeypatch.setattr(MB, "RUNS", runs[:-1])
    with pytest.raises(SystemExit):
        MB.build()
    # (run-2 D15) an ENDPOINT checkpoint whose bytes differ from its runtime record is refused
    ep = R / runs[0][2] / "epoch_ckpt" / "e009" / "model_state_dict.pth"
    monkeypatch.setattr(MB, "RUNS", runs)
    ep.write_bytes(b"changed after the record")
    with pytest.raises(SystemExit, match="bytes differ"):
        MB.build()


def test_close_types():
    out = []
    W._close({"a": 1, "b": [1.0, "x"]}, {"a": 1, "b": [1.0, "x"]}, "r", out)
    assert out == []
    W._close({"a": 1}, {"a": 1.0}, "r", out)
    assert out


def test_manifest_builder_rows():
    assert [r[0] for r in MB.RUNS][:3] == ["FZ", "FZ", "FZ"] and not hasattr(MB, "ENDPOINT_ONLY")
    assert {r[0] for r in MB.RUNS} == {"FZ", "VB2", "VB2D0"} and len(MB.RUNS) == 9 and len(MB.EXPECTED_KEYS) == 9
    assert MB.D0_OUT.endswith("stageBB/d0/out") and W.EXPECTED_KEYS == MB.EXPECTED_KEYS


def test_runner_wiring():
    s = open(os.path.join(HERE, "run_vb2d0_d3.sh")).read()
    assert "vb2d0_d3.py run --manifest $MAN" in s and "STORED_SHA=d697e5e0" in s and "--threads 8" in s and "OMP_NUM_THREADS=8" in s


@pytest.mark.parametrize("val,ok", [("0.0", True), ("0", True), ("0.06", False), ("nan", False), ("inf", False), (None, False), ("abc", False), ("", False)])
def test_completion_gate_requires_vb2d0_weight_decay_zero(stored, val, ok):
    res = run_like(stored)
    r = [x for x in res["rows"] if x["arm"] == "VB2D0"][1]
    if val is None:
        r["context"].pop("weight_decay")
    else:
        r["context"]["weight_decay"] = val
    p = _cg(res, stored)
    assert (not any("VB2D0: weight_decay" in x for x in p)) == ok, (val, p)


@pytest.mark.parametrize("val", ["0.0", "nan", None])
def test_completion_gate_requires_vb2_weight_decay_006(stored, val):
    res = run_like(stored)
    r = [x for x in res["rows"] if x["arm"] == "VB2"][0]
    if val is None:
        r["context"].pop("weight_decay")
    else:
        r["context"]["weight_decay"] = val
    assert any("VB2: weight_decay" in x for x in W.completion_gate(res, []))


def test_stored_vb2_rows_record_weight_decay_006(stored):
    assert all(W.wd_is(r, 0.06) for r in stored["rows"] if r["label"] in W.VB2_ENDPOINT_LABELS)
