"""VB2D0 tests: generator construction, weight-decay log checks, csv rule, smoke_ok resolution gate (tmp_path fixtures only; the real
stageBB/cmds and the pinned check_bb.py are only read)."""
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import check_vb2d0 as V  # noqa: E402
import gen_vb2d0 as G  # noqa: E402


# ---------------- generator ----------------

def test_gen_check_passes_on_written_commands():
    assert G.check(G.commands()) == 0


def test_gen_vb2d0_is_vb2_plus_weight_decay_only():
    for s in G.SRC:
        base = G.load(s, G.pinned())
        new = G.build(base, s).split()
        assert new[new.index("--tag") + 1] == G.new_tag(s)
        new[new.index("--tag") + 1] = s
        assert new == base + ["--weight_decay", "0.0"]


def test_gen_refuses_changed_vb2_command(monkeypatch):
    monkeypatch.setattr(G, "pinned", lambda: {s: "0" * 64 for s in G.SRC})
    with pytest.raises(AssertionError):
        G.commands()


def test_gen_check_fails_on_tampered_file(tmp_path, monkeypatch):
    shutil.copytree(os.path.join(HERE, "cmds"), tmp_path / "cmds")
    p = tmp_path / "cmds" / "td1_nus_V6fK64apG0PSVB2D0_N9_s42.cmd"
    p.write_text(p.read_text().replace("--weight_decay 0.0", "--weight_decay 0.06"))
    monkeypatch.setattr(G, "OUT", str(tmp_path / "cmds"))
    assert G.check(G.commands()) == 1


def test_gen_check_fails_on_whitespace_only_change(tmp_path, monkeypatch):
    shutil.copytree(os.path.join(HERE, "cmds"), tmp_path / "cmds")
    p = tmp_path / "cmds" / "td1_flickr_V6fK64apG0PSVB2D0_N9_s42.cmd"
    p.write_text(p.read_text().replace(" --save ", "  --save ", 1))
    monkeypatch.setattr(G, "OUT", str(tmp_path / "cmds"))
    assert G.check(G.commands()) == 1


def test_armval_is_vb2_plus_weight_decay():
    assert V.CB.ARMVAL["VB2D0"] == dict(V.CB.ARMVAL["VB2"], weight_decay="0.0")


# ---------------- log / csv checks ----------------

def log(n, wd="0.0", lr="1.000e-05", group_wd="0.0", text=False, skip=None, dup=None):
    L = ["[clip-suffix] active: layer-10 prefix -> blocks 10-11", "[clip-suffix] init from verified snapshot x",
         f"[clip-suffix] optimizer group: 32 tensors, 14,175,744 params @ lr=1e-05 weight_decay={group_wd}"]
    for e in range(n):
        if e == skip:
            continue
        L.append(f"[clip-suffix] epoch {e}: effective lr {lr}, weight_decay {wd}")
        if e == dup:
            L.append(f"[clip-suffix] epoch {e}: effective lr {lr}, weight_decay {wd}")
    if text:
        L.append("[clip-text-suffix] optimizer group: 32 tensors")
    return "\n".join(L) + "\n"


def test_wd_log_pass():
    assert all(V.wd_log_checks(log(10), 10).values())


@pytest.mark.parametrize("kw", [dict(wd="0.06"), dict(group_wd="0.06"), dict(text=True), dict(skip=3), dict(dup=4), dict(lr="2.000e-05")])
def test_wd_log_fail(kw):
    assert not all(V.wd_log_checks(log(10, **kw), 10).values()), kw


def test_csv_rule(tmp_path):
    d = tmp_path
    (d / "log.csv").write_text("epoch,train_loss,val_loss,eval_mAP\n0,1.0,2.0,\n1,1.0,2.0,0.5\n")
    assert V.csv_ok(str(d), 2) == []
    (d / "log.csv").write_text("epoch,train_loss,val_loss\n0,1.0,nan\n1,1.0,2.0\n")
    assert V.csv_ok(str(d), 2)
    (d / "log.csv").write_text("epoch,train_loss,val_loss\n0,1.0,2.0\n0,1.0,2.0\n")
    assert V.csv_ok(str(d), 2)


# ---------------- smoke_ok resolution ----------------

def smoke_fixture(tmp_path, checks_ok=True, guards=None, status="rc=0\nseconds=100\n", cmd_line=None, arm="VB2D0"):
    root = tmp_path / "out"; so = root / "VB2D0_smoke"; so.mkdir(parents=True)
    g = guards if guards is not None else {"coco_T10W15": 12000, "nus_base": 3600, "flickr25k_base": 3600}
    json.dump({"arm": arm, "checks": {"a": True, "b": checks_ok}, "guards_s": g}, open(so / "smoke_ok.json", "w"))
    st = tmp_path / "smoke.status"; st.write_text(status)
    cmdf = tmp_path / "smoke.cmd"; cmdf.write_text("python entry -- train_siglip2.py --tag X\n")
    (so / "td1_flickr_V6fK64apG0PSVB2D0SMK_s42.log").write_text(f"GPU=0\nCMD={cmd_line if cmd_line is not None else 'python entry -- train_siglip2.py --tag X'}\nrc=0\n")
    return str(root), str(st), str(cmdf)


def test_resolve_pass(tmp_path):
    root, st, cmdf = smoke_fixture(tmp_path)
    path, probs = V.resolve_smoke_ok(st, root, cmdf)
    assert path and not probs


@pytest.mark.parametrize("kw", [dict(status="rc=12\nseconds=1\n"), dict(status="rc=0\nrc=12\n"), dict(status=""), dict(checks_ok=False),
                                dict(guards={"coco_T10W15": 60, "nus_base": 3600, "flickr25k_base": 3600}),
                                dict(guards={"coco_T10W15": 12000}), dict(guards={"coco_T10W15": True, "nus_base": 3600, "flickr25k_base": 3600}),
                                dict(cmd_line="python other"), dict(arm="VB2")])
def test_resolve_refuses(tmp_path, kw):
    root, st, cmdf = smoke_fixture(tmp_path, **kw)
    path, probs = V.resolve_smoke_ok(st, root, cmdf)
    assert path is None and probs, kw


def test_resolve_refuses_missing_smoke_ok(tmp_path):
    root, st, cmdf = smoke_fixture(tmp_path)
    os.remove(os.path.join(root, "VB2D0_smoke", "smoke_ok.json"))
    assert V.resolve_smoke_ok(st, root, cmdf)[0] is None


def test_resolve_refuses_missing_status(tmp_path):
    root, st, cmdf = smoke_fixture(tmp_path)
    os.remove(st)
    assert V.resolve_smoke_ok(st, root, cmdf)[0] is None


def test_gen_check_arm_difference_alone(tmp_path, monkeypatch):
    # an extra token pair that the expected-content map also holds: only "VB2 + --weight_decay 0.0 only" can see it
    shutil.copytree(os.path.join(HERE, "cmds"), tmp_path / "cmds")
    t = "td1_nus_V6fK64apG0PSVB2D0_N9_s42"
    p = tmp_path / "cmds" / (t + ".cmd")
    p.write_text(p.read_text().rstrip("\n") + " --clip_suffix_lr 2e-05\n")
    cmds = G.commands(); cmds[t] = p.read_text().rstrip("\n")
    monkeypatch.setattr(G, "OUT", str(tmp_path / "cmds"))
    assert G.check(cmds) == 1
