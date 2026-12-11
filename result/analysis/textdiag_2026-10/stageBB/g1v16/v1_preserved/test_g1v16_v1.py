"""G1V16 tests (synthetic args fixtures under tmp_path; the pinned check_g1v15.py / check_bb.py are only imported). Each refusal is
asserted by its own message."""
import hashlib
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import check_g1v16 as C  # noqa: E402

CB, G15 = C.CB, C.G15


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def write_args(d, kv):
    with open(os.path.join(d, "args.txt"), "w") as f:
        for k, v in kv.items():
            f.write(f"{k}{'-' * max(2, 44 - len(k))}{v}\n")


def make_run(root, tag, kv, date="261127", seg="flickr25k_setting1"):
    d = os.path.join(root, f"{date}+{seg}_{tag}{CB.RUN_SUFFIX}")
    os.makedirs(d)
    loc = {"date": date, "tag": repr([tag]), "save_result_path": d, "save_log_path": d + "/", "save_model_state_path": d + "/"}
    write_args(d, {**loc, **kv})
    return d


REF = {"lr": "0.001", "weight_decay": "0.06", "clip_vision_suffix": "True", "train_clip_vision_blocks": "10,11",
       "siglip2_feature_cache_dir": "/c/flickr25k_clip_tokens_s1_v6f_pfx10"}


@pytest.fixture
def root(tmp_path, monkeypatch):
    r = tmp_path / "result"; r.mkdir()
    monkeypatch.setattr(CB, "R", str(r))
    return str(r)


def pair(root, new=None, ref=None, new_seg="flickr25k_setting1"):
    n = make_run(root, C.NEW_TAG, new if new is not None else {**REF, **C.DB_ARGS}, seg=new_seg)
    r = make_run(root, C.REF_TAG, ref if ref is not None else dict(REF), date="261125")
    return n, r


def test_args_pass(root):
    assert C.args_check(*pair(root)) == []


@pytest.mark.parametrize("k", sorted(C.DB_ARGS))
def test_args_refuse_a_missing_db_key(root, k):
    n, r = pair(root, new={**REF, **{x: v for x, v in C.DB_ARGS.items() if x != k}})
    assert any("are not exactly the 3 D-b keys" in p for p in C.args_check(n, r))


@pytest.mark.parametrize("k,v", [("clip_text_suffix", "True"), ("clip_text_suffix_lr", "2e-05"), ("train_clip_text_blocks", "10,11")])
def test_args_refuse_a_non_default_value(root, k, v):
    n, r = pair(root, new={**REF, **C.DB_ARGS, k: v})
    assert f"{k}={v!r}, expected the default {C.DB_ARGS[k]!r}" in C.args_check(n, r)


def test_args_refuse_an_unrelated_new_key(root):
    n, r = pair(root, new={**REF, **C.DB_ARGS, "other_flag": "1"})
    assert any("are not exactly the 3 D-b keys" in p for p in C.args_check(n, r))


def test_args_refuse_a_reference_key_missing(root):
    n, r = pair(root, ref={**REF, "old_flag": "x"})
    assert "reference args keys missing in the new run: ['old_flag']" in C.args_check(n, r)


def test_args_refuse_a_shared_value_difference(root):
    n, r = pair(root, new={**REF, **C.DB_ARGS, "weight_decay": "0.0"})
    assert "weight_decay: new '0.0' vs ref '0.06'" in C.args_check(n, r)


def test_args_refuse_a_wrong_location_key(root):
    n, r = pair(root)
    a = CB.args_raw(n); a["save_log_path"] = "/elsewhere/"; write_args(n, a)
    assert any("save_log_path" in p for p in C.args_check(n, r))


def test_args_refuse_another_dataset_segment(root):
    n, r = pair(root, new_seg="nuswide_setting1")
    assert any(p.startswith("run directory segment") for p in C.args_check(n, r))


def test_vb2_arm_is_the_fz_rule():
    assert G15.NEW_KEYS["vb2"] == G15.NEW_KEYS["fz"] == G15.DB_KEYS and C.ARM == "vb2"


def test_the_reused_g1v15_checker_is_the_pinned_one():
    man = json.load(open(os.path.join(C.TOOLS, "G1V15_MANIFEST.json")))
    p = os.path.join(C.TOOLS, "check_g1v15.py")
    assert man["tools"][p] == sha(p)


def test_main_refuses_an_existing_out(tmp_path):
    o = tmp_path / "o.json"; o.write_text("{}")
    assert C.main(["--new", "x", "--ref", "y", "--new_log", "a", "--ref_log", "b", "--out", str(o)]) == 2


def test_main_pass_needs_literal_true(tmp_path, monkeypatch):
    for vals, rc in (({"a": True}, 0), ({"a": True, "b": False}, 1), ({"a": 1}, 1), ({}, 1)):
        monkeypatch.setattr(C, "run", lambda *a, v=vals: (dict(v), {}))
        out = tmp_path / f"o{len(vals)}{rc}{list(vals.values())}.json"
        assert C.main(["--new", "x", "--ref", "y", "--new_log", "a", "--ref_log", "b", "--out", str(out)]) == rc, vals


def test_run_combines_both_parts(monkeypatch):
    monkeypatch.setattr(C.G15, "check", lambda arm, *a: ({"x": arm == "vb2"}, {}))
    monkeypatch.setattr(C, "args_check", lambda n, r: ["p"])
    ok, info = C.run("n", "r", "a", "b")
    assert ok["A x"] is True and list(ok.values())[-1] is False and info["args_problems"] == ["p"]


def test_runner_wiring():
    s = open(os.path.join(HERE, "g1v16.sh")).read()
    assert "run_arm vb2 td1_flickr_V6fK64apG0PSVB2SMK_s42 td1_flickr_V6fK64apG0PSG1V16VB2SMK_s42 $BB/cmds $BB/PINS_BB_VB2.txt" in s
    assert "$G16/check_g1v16.py --new" in s and "MAN=$G16/G1V16_MANIFEST.json" in s and "run_arm cpd" not in s and "run_arm fz" not in s
    assert f"td1_flickr_V6fK64apG0PSG1V16VB2SMK_s42" == C.NEW_TAG
