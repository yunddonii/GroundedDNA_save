"""(2026-11-25, stage BB) resolve_smoke_ok.py: synthetic trees under tmp_path only (BB_OUT_DIR / BB_RECOVERY_DIR), plus one read-only
check that the REAL recovery folders resolve (real artifact, not a synthetic test)."""
import json, os, subprocess, sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); TOOL = os.path.join(HERE, "resolve_smoke_ok.py")
G = {"coco_T10W15": 8400, "nus_base": 3600, "flickr25k_base": 3600}


def _run(tmp_path, arm="FZ"):
    env = dict(os.environ, BB_OUT_DIR=str(tmp_path / "out"), BB_RECOVERY_DIR=str(tmp_path / "rec")); env.pop("PYTHONPATH", None)
    p = subprocess.run([sys.executable, TOOL, arm], env=env, capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def _tree(tmp_path, original_ok=False, manifest=True, man_over=None, rec_ok=True, guards=G, arm="FZ"):
    so = tmp_path / "out" / f"{arm}_smoke"; so.mkdir(parents=True)
    if original_ok:
        (so / "smoke_ok.json").write_text(json.dumps({"guards_s": guards}))
    rd = tmp_path / "rec" / f"{arm}_smoke"; rd.mkdir(parents=True)
    if manifest:
        m = {"arm": arm, "original_smoke_dir": str(so), "near_rc": 0, "check_smoke_rc": 0}; m.update(man_over or {})
        (rd / "RECOVERY_MANIFEST.json").write_text(json.dumps(m))
    if rec_ok:
        (rd / "smoke_ok.json").write_text(json.dumps({"guards_s": guards}))
    return so, rd


def test_original_smoke_ok_is_used_first(tmp_path):
    so, rd = _tree(tmp_path, original_ok=True)
    rc, out, _ = _run(tmp_path); assert rc == 0 and out == str(so / "smoke_ok.json")


def test_recovery_smoke_ok_used_when_manifest_agrees(tmp_path):
    so, rd = _tree(tmp_path)
    rc, out, _ = _run(tmp_path); assert rc == 0 and out == str(rd / "smoke_ok.json")


@pytest.mark.parametrize("kw,needle", [
    ({"manifest": False}, "no recovery manifest"),
    ({"man_over": {"arm": "VB2"}}, "arm"),
    ({"man_over": {"original_smoke_dir": "/elsewhere/FZ_smoke"}}, "names"),
    ({"man_over": {"near_rc": 1}}, "near_rc"),
    ({"man_over": {"check_smoke_rc": 1}}, "check_smoke_rc"),
    ({"man_over": {"check_smoke_rc": 99}}, "check_smoke_rc"),
    ({"rec_ok": False}, "missing"),
    ({"guards": {"coco_T10W15": 8400, "nus_base": 3600}}, "guards"),
    ({"guards": {"coco_T10W15": "8400", "nus_base": 3600, "flickr25k_base": 3600}}, "guards"),
])
def test_recovery_refusals(tmp_path, kw, needle):
    _tree(tmp_path, **kw)
    rc, out, err = _run(tmp_path); assert rc == 1 and out == "" and needle in err, (rc, out, err)


def test_empty_original_smoke_ok_is_refused_not_skipped(tmp_path):
    so, rd = _tree(tmp_path); (so / "smoke_ok.json").write_text("")
    rc, out, err = _run(tmp_path); assert rc == 1 and "empty" in err


def test_bad_arm_usage(tmp_path):
    assert _run(tmp_path, arm="CPD")[0] == 2


@pytest.mark.parametrize("arm", ["FZ", "VB2"])
def test_real_recovery_folders_resolve(arm):            # real artifact, read only
    env = dict(os.environ); env.pop("PYTHONPATH", None); env.pop("BB_OUT_DIR", None); env.pop("BB_RECOVERY_DIR", None)
    if not os.path.isfile(os.path.join(HERE, "out_rescore_near_20261125", f"{arm}_smoke", "RECOVERY_MANIFEST.json")):
        pytest.skip("recovery folder not present")
    p = subprocess.run([sys.executable, TOOL, arm], env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and p.stdout.strip().endswith(f"out_rescore_near_20261125/{arm}_smoke/smoke_ok.json"), (p.stdout, p.stderr)
