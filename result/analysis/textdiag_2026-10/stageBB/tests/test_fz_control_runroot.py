"""(2026-11-25, stage BB section 5.2 package, development copy) fz_oldcache_control.source_location_problem: which source checkpoint
locations a control may be built from. Synthetic sidecars under tmp_path, plus a read-only check of the real FZ smoke sidecar (format).
Target: FZC_UNDER_TEST (default: stageBB/fz_oldcache_control.py)."""
import glob, importlib.util, json, os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def _m():
    p = os.environ.get("FZC_UNDER_TEST", os.path.join(os.path.dirname(HERE), "fz_oldcache_control.py"))
    spec = importlib.util.spec_from_file_location("fzc_dev", p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def _dir(tmp_path, name, args=True):
    d = tmp_path / name; d.mkdir(parents=True)
    (d / "model_state_dict.pth").write_bytes(b"x")
    if args:
        (d / "args.txt").write_text("epoch---60\n")
    return str(d), str(d / "model_state_dict.pth")


def test_epoch_dir_rule_unchanged(tmp_path):
    m = _m(); d, src = _dir(tmp_path, "run/epoch_ckpt/e009")
    assert m.source_location_problem(d, src, {"checkpoint_epoch_zero_based": 9}) is None
    assert "does not match" in m.source_location_problem(d, src, {"checkpoint_epoch_zero_based": 8})
    assert "does not match" in m.source_location_problem(d, src, {"checkpoint_epoch_zero_based": "9"})
    assert "does not match" in m.source_location_problem(d, src, {})


def test_run_root_accepted_only_when_the_sidecar_names_this_file(tmp_path):
    m = _m(); d, src = _dir(tmp_path, "runroot")
    assert m.source_location_problem(d, src, {"checkpoint_epoch_zero_based": 1, "checkpoint_path": src}) is None
    other = str(tmp_path / "elsewhere" / "model_state_dict.pth")
    assert "names" in m.source_location_problem(d, src, {"checkpoint_epoch_zero_based": 1, "checkpoint_path": other})
    assert "names" in m.source_location_problem(d, src, {"checkpoint_epoch_zero_based": 1})
    assert "integer epoch" in m.source_location_problem(d, src, {"checkpoint_epoch_zero_based": "1", "checkpoint_path": src})
    assert "integer epoch" in m.source_location_problem(d, src, {"checkpoint_epoch_zero_based": -1, "checkpoint_path": src})


def test_run_root_without_args_is_refused(tmp_path):
    m = _m(); d, src = _dir(tmp_path, "bare", args=False)
    assert "neither" in m.source_location_problem(d, src, {"checkpoint_epoch_zero_based": 1, "checkpoint_path": src})


def test_real_fz_smoke_sidecar_format_is_accepted():
    runs = glob.glob("/home/yschoi/GroundedDNA/result/*_td1_flickr_V6fK64apG0PSFZSMK_s42+bs+64+e+60+proj_lr+0.001")
    if len(runs) != 1:
        pytest.skip("FZ smoke run not available")
    src = os.path.join(runs[0], "model_state_dict.pth"); rtj = json.load(open(src + ".runtime.json"))      # read only
    assert _m().source_location_problem(runs[0], src, rtj) is None
    assert rtj["checkpoint_epoch_zero_based"] == 1
