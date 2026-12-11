"""(G1V16 manifest v2, supervision b7320b4a section 3) the reference run's args.txt is a recorded manifest input: make records it, verify
passes when it is unchanged and refuses it changed or missing; make refuses a reference without it. Synthetic tmp_path tree only."""
import hashlib
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import g1v16_manifest as M  # noqa: E402

TAG = "td1_flickr_V6fK64apG0PSVB2SMK_s42"


@pytest.fixture
def fx(tmp_path, monkeypatch):
    R = tmp_path / "result"; R.mkdir()
    rd = R / f"261125+flickr25k_setting1_{TAG}{M.SUF}"; rd.mkdir()
    for f in M.RUN_FILES:
        (rd / f).write_text(f"content of {f}\n")
    log = tmp_path / "ref.log"; log.write_text("GPU=2\n")
    cmd = tmp_path / "ref.cmd"; cmd.write_text(f"python x --tag {TAG}\n")
    pins = tmp_path / "PINS.txt"; pins.write_text("0" * 64 + "  /x\n")
    tools = []
    for i in range(2):
        t = tmp_path / f"tool{i}.py"; t.write_text(f"x = {i}\n"); tools.append(str(t))
    opt = tmp_path / "opt.json"; json.dump({"pass": True}, open(opt, "w"))
    dev = tmp_path / "dev"; dev.mkdir(); (dev / "POST_APPLY_SHA256.txt").write_text("a  b\n")
    monkeypatch.setattr(M, "R", str(R))
    monkeypatch.setattr(M, "ARMS", {"vb2": {"tag": TAG, "log": str(log), "cmd": str(cmd), "pins": str(pins)}})
    monkeypatch.setattr(M, "TOOL_FILES", tuple(tools))
    monkeypatch.setattr(M, "OPT_RESULT", str(opt))
    monkeypatch.setattr(M, "DEV", str(dev))
    return rd, str(tmp_path / "man.json")


def test_args_txt_is_a_run_file():
    assert "args.txt" in M.RUN_FILES and len(M.RUN_FILES) == 6


def test_make_records_args_and_verify_passes(fx):
    rd, man = fx
    M.make(man)
    files = json.load(open(man))["arms"]["vb2"]["files"]
    assert str(rd / "args.txt") in files and M.verify(man) == 0


def test_verify_refuses_a_changed_args(fx):
    rd, man = fx
    M.make(man)
    (rd / "args.txt").write_text("weight_decay------0.0\n")
    assert M.verify(man) == 1


def test_verify_refuses_a_missing_args(fx):
    rd, man = fx
    M.make(man)
    os.remove(rd / "args.txt")
    assert M.verify(man) == 1


def test_make_refuses_a_reference_without_args(fx):
    rd, man = fx
    os.remove(rd / "args.txt")
    with pytest.raises(SystemExit):
        M.make(man)
    assert not os.path.exists(man)


def test_real_manifest_v2_records_the_reference_args():
    m = json.load(open(os.path.join(HERE, "G1V16_MANIFEST.json")))
    a = m["arms"]["vb2"]
    p = os.path.join(a["ref_dir"], "args.txt")
    assert a["files"][p] == hashlib.sha256(open(p, "rb").read()).hexdigest()
