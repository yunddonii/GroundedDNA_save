"""D-1/D-2 v2 launch path (supervision 22:51 §6): production entry refuses non-production SR modules and any code file
but the one validated CURRENT s42 file; axes are built with_captions=False; the launcher strips SR_SRC / PYTHONPATH.
No real code / annotation / instance file is read: the production-module refusal happens before any read, and every
other check uses synthetic files via monkeypatch."""
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import diag_d1d2 as DG

DIAG_DIR = os.path.dirname(os.path.abspath(DG.__file__))
REAL_RUNNER = os.environ.get("RUN_D1D2", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "run_d1d2.sh"))


def test_production_entry_refuses_a_synthetic_sr_src(tmp_path):
    fake = tmp_path / "fake_sr"
    fake.mkdir()
    for f in ("sr_axes.py", "sr_data.py", "sr_metrics.py", "sr_score.py", "sr_text.py"):
        shutil.copy2(os.path.join(DG.PROD_SR, f), fake / f)          # importable copies outside production
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["SR_SRC"] = str(fake)
    out = tmp_path / "o.json"
    # Real-data guard: even if the production check were removed, no real code / annotation / cache file can be opened
    # (an audit hook refuses those opens), so this test can never start an unapproved real D-1/D-2 computation.
    guard = (
        "import sys, runpy\n"
        "BLOCK = ('/home/yschoi/GroundedDNA/dataset', '/home/yschoi/gdna_cache_dense', '/data/',\n"
        "         '/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/out')\n"
        "def hook(ev, args):\n"
        "    if ev == 'open' and isinstance(args[0], str) and args[0].startswith(BLOCK):\n"
        "        raise PermissionError('real-data guard: ' + args[0])\n"
        "sys.addaudithook(hook)\n"
        f"sys.argv = ['diag_d1d2.py', '--codes', 'CURRENT_s42={DG.CURRENT_PATH}', '--out', {str(out)!r}]\n"
        f"runpy.run_path({os.path.join(DIAG_DIR, 'diag_d1d2.py')!r}, run_name='__main__')\n")
    r = subprocess.run([sys.executable, "-I", "-c", guard], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "production directory" in r.stderr and not out.exists()
    assert "real-data guard" not in r.stderr


def test_production_modules_accepts_the_real_directory():
    if os.path.realpath(os.environ.get("SR_SRC", DG.PROD_SR)) != os.path.realpath(DG.PROD_SR):
        pytest.skip("synthetic SR_SRC in use")
    deps = DG.production_modules()
    assert set(deps) == {"sr_axes", "sr_data", "sr_metrics", "sr_score", "sr_text"}


def fixed_files(tmp_path, monkeypatch, sidecar_sha=None, v4=None):
    z = {"x": np.arange(3)}
    p = tmp_path / "CURRENT_coco_s42.npz"
    np.savez(p, **z)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    side = tmp_path / "side.json"
    side.write_text(json.dumps({"npz_sha256": sidecar_sha or h}))
    v4p = tmp_path / "v4.json"
    v4p.write_text(json.dumps(v4 or {"pass": True, "arm": "CURRENT", "dataset": "coco", "seed": "42"}))
    monkeypatch.setattr(DG, "CURRENT_PATH", str(p))
    monkeypatch.setattr(DG, "CURRENT_SHA", h)
    monkeypatch.setattr(DG, "CURRENT_SIDECAR", str(side))
    monkeypatch.setattr(DG, "CURRENT_V4", str(v4p))
    return p


def test_fixed_code_file_is_loaded_from_the_hashed_bytes(tmp_path, monkeypatch):
    p = fixed_files(tmp_path, monkeypatch)
    z, info = DG.load_fixed_codes(f"CURRENT_s42={p}")
    assert z["x"].tolist() == [0, 1, 2] and info["sha256"] == DG.CURRENT_SHA


@pytest.mark.parametrize("case", ["name", "path", "sha", "sidecar", "v4_fail", "v4_arm"])
def test_fixed_code_file_refusals(tmp_path, monkeypatch, case):
    p = fixed_files(tmp_path, monkeypatch,
                    sidecar_sha=("0" * 64 if case == "sidecar" else None),
                    v4=({"pass": False, "arm": "CURRENT", "dataset": "coco", "seed": 42} if case == "v4_fail" else
                        {"pass": True, "arm": "OFF", "dataset": "coco", "seed": 42} if case == "v4_arm" else None))
    spec = f"CURRENT_s42={p}"
    if case == "name":
        spec = f"OFF_s42={p}"
    elif case == "path":
        other = tmp_path / "copy.npz"
        shutil.copy2(p, other)
        spec = f"CURRENT_s42={other}"
    elif case == "sha":
        # the records (pinned sha AND sidecar) both claim another file: only the hash of the loaded bytes can catch it
        monkeypatch.setattr(DG, "CURRENT_SHA", "f" * 64)
        (tmp_path / "side.json").write_text(json.dumps({"npz_sha256": "f" * 64}))
    with pytest.raises(DG.DiagError, match=("sha256" if case == "sha" else None)):
        DG.load_fixed_codes(spec)


def test_main_builds_axes_without_captions(tmp_path, monkeypatch):
    from test_d1d2 import synth_population
    axes, z, loader, _ = synth_population()
    p = fixed_files(tmp_path, monkeypatch)              # writes the side / v4 records, then the synthetic codes replace p
    np.savez(p, **z)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    monkeypatch.setattr(DG, "CURRENT_PATH", str(p))
    monkeypatch.setattr(DG, "CURRENT_SHA", h)
    (tmp_path / "side.json").write_text(json.dumps({"npz_sha256": h}))
    calls = []

    def fake_build(ds, *a, **k):
        calls.append((ds, a, k))
        return axes
    monkeypatch.setattr(DG.AX, "build_axes", fake_build)
    monkeypatch.setattr(DG, "load_instances", lambda split: loader(split))
    fake_inst = {s: str(tmp_path / f"inst_{s}.json") for s in ("train2014", "val2014")}
    for f in fake_inst.values():
        with open(f, "w") as fh:
            fh.write("{}")
    monkeypatch.setattr(DG.D, "INSTANCES", fake_inst)
    monkeypatch.setattr(DG, "production_modules", lambda: {"stub": True})
    out = tmp_path / "o.json"
    assert DG.main(["--codes", f"CURRENT_s42={p}", "--out", str(out)]) == 0
    assert calls == [("coco", (), {"with_captions": False})]
    res = json.loads(out.read_text())
    assert res["codes"]["scope"].startswith("the one previously validated")


FAKE_PY = r'''#!/usr/bin/env bash
echo "SR_SRC=${SR_SRC-<unset>} PYTHONPATH=${PYTHONPATH-<unset>} ARGS=$*" >> "$CALLS"
prev=""; for a in "$@"; do [ "$prev" = "--out" ] && echo '{}' > "$a"; prev="$a"; done
exit 0
'''


def runner_copy(tmp_path):
    d = tmp_path / "diag"
    d.mkdir()
    pinned = d / "pinned.txt"
    pinned.write_text("x")
    (d / "PINS_D1D2_v2.txt").write_text(f"{hashlib.sha256(b'x').hexdigest()}  {pinned}\n")
    py = tmp_path / "fakepy"
    py.write_text(FAKE_PY)
    py.chmod(0o755)
    src = open(REAL_RUNNER).read()
    real_d = "D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/diag\n"
    real_py = "PY=/home/yschoi/.conda/envs/dna_hashing/bin/python\n"
    assert src.count(real_d) == 1 and src.count(real_py) == 1
    r = tmp_path / "run_copy.sh"
    r.write_text(src.replace(real_d, f"D={d}\n").replace(real_py, f"PY={py}\n"))
    return d, r


def test_launcher_strips_sr_src_and_pythonpath(tmp_path):
    d, r = runner_copy(tmp_path)
    calls = tmp_path / "calls.txt"
    env = {**os.environ, "CALLS": str(calls), "SR_SRC": "/tmp/evil_sr", "PYTHONPATH": "/tmp/evil_pp"}
    p = subprocess.run(["bash", str(r)], env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    line = calls.read_text().strip()
    assert "SR_SRC=<unset>" in line and "PYTHONPATH=<unset>" in line and "-I" in line


def test_launcher_refuses_broken_pins_and_existing_output(tmp_path):
    d, r = runner_copy(tmp_path)
    env = {**os.environ, "CALLS": str(tmp_path / "calls.txt")}
    (d / "pinned.txt").write_text("tampered")
    assert subprocess.run(["bash", str(r)], env=env, capture_output=True, timeout=60).returncode == 3
    (d / "pinned.txt").write_text("x")
    (d / "out_d1d2_s42").mkdir()
    assert subprocess.run(["bash", str(r)], env=env, capture_output=True, timeout=60).returncode == 4
    assert not (tmp_path / "calls.txt").exists()
