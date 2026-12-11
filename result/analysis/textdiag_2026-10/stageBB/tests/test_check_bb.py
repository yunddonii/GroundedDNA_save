"""(2026-11-25, stage BB; supervision B4 / B5 / B2 follow-up) check_bb.py CLI and run-presence rules; fz_oldcache_control.py sidecar rule.
Synthetic trees under tmp_path only (BB_RESULT_ROOT / BB_OUT_ROOT); the real result tree, checkpoints and caches are not touched."""
import importlib.util, json, os, subprocess, sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHK = os.path.join(HERE, "check_bb.py"); FZC = os.path.join(HERE, "fz_oldcache_control.py"); PY = sys.executable
TAG = "td1_flickr_V6fK64apG0PSFZSMK_s42"; REF = "td1_flickr_V6fK64apG0PSCPDSMK_s42"; SUF = "+bs+64+e+60+proj_lr+0.001"


def _cli(args, tmp_path):
    env = dict(os.environ, BB_RESULT_ROOT=str(tmp_path / "res"), BB_OUT_ROOT=str(tmp_path / "out")); env.pop("PYTHONPATH", None)
    os.makedirs(tmp_path / "res", exist_ok=True); os.makedirs(tmp_path / "out", exist_ok=True)
    return subprocess.run([PY, CHK] + args, env=env, capture_output=True, text=True, timeout=120).returncode


def test_cli_dispatch(tmp_path):
    assert _cli(["--help"], tmp_path) == 0
    assert _cli(["--check-smoke", "FZ"], tmp_path) == 1           # parsed and dispatched; the (empty) smoke fails its checks
    assert _cli(["--check-cells", "VB2"], tmp_path) == 1
    assert _cli(["--check-scoring", "FZ"], tmp_path) == 1
    assert _cli(["--check-smoke", "BAD"], tmp_path) == 2           # unknown arm
    assert _cli(["--check-smoke"], tmp_path) == 2                  # missing arm
    assert _cli(["--check-smoke", "FZ", "--check-cells", "FZ"], tmp_path) == 2   # exactly one mode
    assert _cli([], tmp_path) == 2
    assert _cli(["check-smoke", "FZ"], tmp_path) == 2              # the old positional form is gone


def _load(monkeypatch, tmp_path):
    monkeypatch.setenv("BB_RESULT_ROOT", str(tmp_path / "res")); monkeypatch.setenv("BB_OUT_ROOT", str(tmp_path / "out"))
    spec = importlib.util.spec_from_file_location("check_bb_under_test", CHK); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    # every content check passes: only run presence can decide the verdict
    monkeypatch.setattr(m, "args_ok", lambda *a, **k: []); monkeypatch.setattr(m, "finite_epochs", lambda d, n: (n, []))
    monkeypatch.setattr(m, "log_checks", lambda *a, **k: {"log": True}); monkeypatch.setattr(m, "ckpt_checks", lambda *a, **k: {"ckpt": True})
    monkeypatch.setattr(m, "scorer_checks", lambda *a, **k: {"scorers": True})
    return m


def _smoke_tree(tmp_path, n_target=1, n_ref=1):
    so = tmp_path / "out" / "FZ_smoke"; so.mkdir(parents=True)
    (so / "cells.txt").write_text(f"0|{TAG}\n"); (so / "times.txt").write_text("start 1000\nend 1100\n")
    for i in range(n_target):
        d = tmp_path / "res" / f"26112{i}+flickr25k_setting1_{TAG}{SUF}"; d.mkdir(parents=True); (d / "model_state_dict.pth").write_bytes(b"x")
    for i in range(n_ref):
        (tmp_path / "res" / f"26112{i}+flickr25k_setting1_{REF}{SUF}").mkdir(parents=True)


@pytest.mark.parametrize("n_target,n_ref,expect", [(1, 1, 0), (1, 0, 1), (1, 2, 1), (0, 1, 1), (2, 1, 1)])
def test_smoke_requires_unique_target_and_reference(monkeypatch, tmp_path, n_target, n_ref, expect):
    m = _load(monkeypatch, tmp_path); _smoke_tree(tmp_path, n_target, n_ref)
    assert m.check_smoke("FZ") == expect
    assert os.path.exists(tmp_path / "out" / "FZ_smoke" / "smoke_ok.json") == (expect == 0)


def test_cells_require_unique_reference(monkeypatch, tmp_path):
    m = _load(monkeypatch, tmp_path)
    run = tmp_path / "out" / "FZ" / "run"; run.mkdir(parents=True)
    tags = [m.tagof(ds, "FZ") for ds in m.DS]; (run / "cells.txt").write_text("".join(f"0|{t}\n" for t in tags))
    for t in tags:
        (tmp_path / "res" / f"261125+x_{t}{SUF}").mkdir(parents=True)
    for t in tags[:2]:                                                     # the NUS? no: the third dataset's CPD reference is missing
        (tmp_path / "res" / f"261124+x_{t.replace('FZ', 'CPD', 1)}{SUF}").mkdir(parents=True)
    assert m.check_cells("FZ") == 1
    (tmp_path / "res" / f"261124+x_{tags[2].replace('FZ', 'CPD', 1)}{SUF}").mkdir(parents=True)
    assert m.check_cells("FZ") == 0                                         # control: all references present


def _fz_ckpt(tmp_path, sidecar=True, epoch=9, good_sha=True):
    import hashlib
    d = tmp_path / "run" / "epoch_ckpt" / "e009"; d.mkdir(parents=True)
    (d / "args.txt").write_text("clip_vision_suffix---------True\ntrain_clip_vision_blocks---\nsiglip2_feature_cache_dir---/nonexistent_pfx10\n")
    (d / "model_state_dict.pth").write_bytes(b"not a real checkpoint")
    if sidecar:
        sha = hashlib.sha256(b"not a real checkpoint").hexdigest() if good_sha else "0" * 64
        (d / "model_state_dict.pth.runtime.json").write_text(json.dumps({"checkpoint_epoch_zero_based": epoch, "checkpoint_sha256": sha}))
    return d


@pytest.mark.parametrize("kw,msg", [({"sidecar": False}, "runtime sidecar missing"), ({"epoch": 8}, "does not match the checkpoint directory"),
                                    ({"good_sha": False}, "checkpoint_sha256 differs")])
def test_fz_control_refuses_without_a_matching_sidecar(tmp_path, kw, msg):
    d = _fz_ckpt(tmp_path, **kw); out = tmp_path / "ctrl"
    p = subprocess.run([PY, FZC, "--ckpt_dir", str(d), "--out_dir", str(out)], capture_output=True, text=True, timeout=120)
    assert p.returncode != 0 and msg in (p.stderr + p.stdout)
    assert not out.exists() or not os.listdir(out)                          # nothing written


def test_fz_control_passes_the_sidecar_gate_then_needs_identity(tmp_path):
    # control: a matching sidecar passes the gate; the run then stops at the (missing) prefix cache identity, still writing nothing
    d = _fz_ckpt(tmp_path); out = tmp_path / "ctrl"
    env = dict(os.environ, BB_SOURCE_TREE="/home/yschoi/gdna_bb_dev/src_20261125"); env.pop("PYTHONPATH", None)
    p = subprocess.run([PY, FZC, "--ckpt_dir", str(d), "--out_dir", str(out)], capture_output=True, text=True, timeout=300, env=env)
    assert p.returncode != 0 and "prefix cache directory is missing" in (p.stderr + p.stdout)
    assert not out.exists() or not os.listdir(out)
