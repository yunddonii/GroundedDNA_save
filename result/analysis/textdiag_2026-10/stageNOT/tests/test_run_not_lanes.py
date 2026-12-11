"""(2026-12-03, NOT package) Tests of run_not_lanes.sh. No GPU, no trainer, no real data: nvidia-smi and df are fake executables first on
PATH. Part 1 runs the REAL script and checks every refusal that must happen before a cell starts (and that the root is not created).
Part 2 runs a scratch COPY whose only differences are PY= (a shim that stands in for the trainer / reuse step and otherwise execs the
real interpreter) and MANIFEST= (a one-file scratch manifest); the test asserts that diff first. It checks exit-with-the-child's-status,
the per-step timeout (rc 124), a signal (rc 124), the reuse failure code and the lane-order exit.
Run:  PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider --basetemp <scratch> tests/test_run_not_lanes.py
"""
import hashlib
import json
import os
import signal
import subprocess
import time

import pytest

NOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANE = os.path.join(NOT, "run_not_lanes.sh")
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
TO = "bee2018=130m/110m bee2021=170m/180m"
GOOD_SHA = "a" * 64

FAKE_SMI = r'''#!/usr/bin/env bash
[[ -n "${FAKE_SMI_FAIL:-}" ]] && exit 9
case "$*" in
  *--query-gpu=index*) for g in ${FAKE_GPUS:-0 1 2 3 4 5}; do echo "$g"; done ;;
  *--query-compute-apps=gpu_uuid*) for g in ${FAKE_BUSY:-}; do echo "GPU-fake-uuid-$g"; done ;;
  *--query-gpu=uuid*) echo "GPU-fake-uuid-${@: -1}" ;;
  *) exit 3 ;;
esac
'''
FAKE_DF = r'''#!/usr/bin/env bash
echo " Avail"; echo "${FAKE_AVAIL_KIB:-99999999}"
'''
SHIM = r'''#!/usr/bin/env bash
REAL=/home/yschoi/.conda/envs/dna_hashing/bin/python
for a in "$@"; do
  case "$a" in
    */train_native_dna_baseline.py) [[ -n "${SHIM_SLEEP:-}" ]] && exec sleep "$SHIM_SLEEP"; exit "${SHIM_TRAIN_RC:-37}" ;;
    */not_reuse_check.py) exit "${SHIM_REUSE_RC:-1}" ;;
  esac
done
exec "$REAL" "$@"
'''


def _exe(path, text):
    open(path, "w").write(text); os.chmod(path, 0o755)


@pytest.fixture()
def env(tmp_path):
    b = tmp_path / "bin"; b.mkdir()
    _exe(b / "nvidia-smi", FAKE_SMI); _exe(b / "df", FAKE_DF)
    e = dict(os.environ, PATH=f"{b}:{os.environ['PATH']}", NOT_TIMEOUTS=TO, PYTHONDONTWRITEBYTECODE="1")
    e.pop("PYTHONPATH", None)
    return e


def run(args, env, script=LANE, timeout=600):
    return subprocess.run(["bash", script] + [str(a) for a in args], env=env, capture_output=True, text=True, timeout=timeout)


# ---------------- part 1: the real script, refusals before any cell ----------------
@pytest.mark.parametrize("args,extra_env,rc", [
    (["ROOT", "-", GOOD_SHA], {}, 2),                                                           # usage
    (["ROOT", "-", GOOD_SHA, "3=bee2018:Flickr25k:43"], {"NOT_TIMEOUTS": ""}, 2),               # timeouts missing
    (["ROOT", "-", GOOD_SHA, "3=bee2018:Flickr25k:43"], {"NOT_TIMEOUTS": "bee2018=130/110m bee2021=170m/180m"}, 2),
    (["ROOT", "-", GOOD_SHA, "3=bee2018:Flickr25k:43"], {"NOT_TIMEOUTS": "bee2018=130m/110m"}, 2),
    (["ROOT", "7", GOOD_SHA, "3=bee2018:Flickr25k:43"], {}, 2),                                 # smoke not a multiple of 5
    (["ROOT", "-", "abc", "3=bee2018:Flickr25k:43"], {}, 2),                                    # malformed manifest sha
    (["ROOT", "-", GOOD_SHA, "x=bee2018:Flickr25k:43"], {}, 2),                                 # bad GPU token
    (["ROOT", "-", GOOD_SHA, "3=koike2024:Flickr25k:43"], {}, 2),                               # method
    (["ROOT", "-", GOOD_SHA, "3=bee2018:CIFAR10:43"], {}, 2),                                   # dataset
    (["ROOT", "-", GOOD_SHA, "3=bee2018:Flickr25k:45"], {}, 2),                                 # seed
    (["ROOT", "-", GOOD_SHA, "3=bee2018:Flickr25k:43:x"], {}, 2),                               # extra field
    (["ROOT", "10", GOOD_SHA, "3=bee2018:Flickr25k:42"], {}, 2),                                # seed 42 cannot be a smoke
    (["ROOT", "-", GOOD_SHA, "3=bee2018:Flickr25k:43", "3=bee2021:Flickr25k:43"], {}, 15),      # duplicate GPU
    (["ROOT", "-", GOOD_SHA, "3=bee2018:Flickr25k:43", "4=bee2018:Flickr25k:43"], {}, 15),      # duplicate cell across lanes
    (["ROOT", "-", GOOD_SHA, "3=bee2018:Flickr25k:43,bee2018:Flickr25k:43"], {}, 15),           # duplicate cell in a lane
    (["ROOT", "-", GOOD_SHA, "7=bee2018:Flickr25k:43"], {}, 15),                                # unknown GPU
    (["ROOT", "-", GOOD_SHA, "3=bee2018:Flickr25k:43", "4=bee2021:Flickr25k:43"], {"FAKE_BUSY": "4"}, 15),  # busy GPU
    (["ROOT", "-", GOOD_SHA, "3=bee2018:Flickr25k:43"], {"FAKE_SMI_FAIL": "1"}, 15),            # nvidia-smi fails
    (["ROOT", "-", GOOD_SHA, "3=bee2018:Flickr25k:43"], {"FAKE_AVAIL_KIB": "1000"}, 16),        # disk floor
])
def test_refusals_before_any_cell(tmp_path, env, args, extra_env, rc):
    root = tmp_path / "root"
    args = [str(root) if a == "ROOT" else a for a in args]
    env.update(extra_env)
    p = run(args, env)
    assert p.returncode == rc, (p.returncode, p.stderr)
    assert not root.exists()


def test_existing_root_refused_and_untouched(tmp_path, env):
    root = tmp_path / "root"; root.mkdir(); (root / "keep").write_text("x")
    p = run([root, "-", GOOD_SHA, "3=bee2018:Flickr25k:43"], env)
    assert p.returncode == 6 and sorted(os.listdir(root)) == ["keep"]


def test_manifest_mismatch_at_start(tmp_path, env):
    root = tmp_path / "root"
    p = run([root, "-", GOOD_SHA, "3=bee2018:Flickr25k:43"], env)
    assert p.returncode == 7
    st = (root / "logs" / "run.status").read_text()
    assert "exec_manifest_start=MISMATCH" in st and "refusing to start" in st and "run done rc=7" in st
    assert os.listdir(root / "cells") == [] and not list((root / "logs").glob("gpu*.status"))


# ---------------- part 2: a scratch copy with PY / MANIFEST replaced ----------------
@pytest.fixture()
def copy(tmp_path):
    shim = tmp_path / "pyshim"; _exe(shim, SHIM)
    man_file = tmp_path / "pinned.txt"; man_file.write_text("pinned\n")
    man = tmp_path / "MAN.json"
    json.dump({"files": [{"path": str(man_file), "sha256": hashlib.sha256(b"pinned\n").hexdigest()}]}, open(man, "w"))
    src = open(LANE).read().splitlines(keepends=True)
    out, changed = [], []
    for line in src:
        if line.startswith("PY="):
            line = f"PY={shim}\n"; changed.append("PY")
        elif line.startswith("MANIFEST="):
            line = f"MANIFEST={man}\n"; changed.append("MANIFEST")
        out.append(line)
    assert changed == ["PY", "MANIFEST"]
    script = tmp_path / "lane_copy.sh"; script.write_text("".join(out))
    diff = subprocess.run(["diff", LANE, str(script)], capture_output=True, text=True).stdout
    assert sorted(l for l in diff.splitlines() if l[:1] in "<>") == sorted(
        [f"< PY={PY}", f'< MANIFEST="$NOT/NOT_EXEC_MANIFEST.json"', f"> PY={shim}", f"> MANIFEST={man}"])
    return {"script": str(script), "sha": hashlib.sha256(open(man, "rb").read()).hexdigest(), "pinned": man_file}


def _lines(p):
    return [json.loads(x) for x in open(p).read().splitlines()]


def test_exit_with_child_status(tmp_path, env, copy):
    root = tmp_path / "root"
    p = run([root, "-", copy["sha"], "3=bee2018:Flickr25k:43,bee2021:NUSWIDE:44"], env, script=copy["script"])
    assert p.returncode == 37, p.stderr
    st = (root / "logs" / "gpu3.status").read_text()
    assert "bee2018:Flickr25k:43 rc=37" in st and "bee2021:NUSWIDE:44 rc=37" in st and "worker done rc=37" in st
    assert "stage1 argv:" in st and "--seed 43" in st and "--seed 44" in st
    recs = _lines(root / "records" / "cells.jsonl")
    assert [(r["cell"], r["rc"], r["endpoint"]) for r in recs] == [("bee2018:Flickr25k:43", 37, None), ("bee2021:NUSWIDE:44", 37, None)]
    rs = (root / "logs" / "run.status").read_text()
    assert "exec_manifest_start=OK" in rs and "exec_manifest_end=OK" in rs and "run done rc=37" in rs


def test_lane_order_exit_and_reuse_code(tmp_path, env, copy):
    root = tmp_path / "root"
    env["SHIM_TRAIN_RC"] = "41"
    p = run([root, "-", copy["sha"], "4=bee2018:MSCOCO:42", "5=bee2018:Flickr25k:43"], env, script=copy["script"])
    assert p.returncode == 12, p.stderr                       # first lane in LANE order: the seed-42 reuse step failed -> 12
    assert "bee2018:MSCOCO:42 rc=12" in (root / "logs" / "gpu4.status").read_text()
    assert "bee2018:Flickr25k:43 rc=41" in (root / "logs" / "gpu5.status").read_text()
    rs = (root / "logs" / "run.status").read_text()
    assert "worker gpu=4 rc=12" in rs and "worker gpu=5 rc=41" in rs and "run done rc=12" in rs


def test_step_timeout_is_124(tmp_path, env, copy):
    root = tmp_path / "root"
    env.update(NOT_TIMEOUTS="bee2018=1m/1m bee2021=1m/1m", SHIM_SLEEP="300")
    t0 = time.time()
    p = run([root, "10", copy["sha"], "3=bee2018:Flickr25k:43"], env, script=copy["script"], timeout=200)
    assert p.returncode == 124 and 55 < time.time() - t0 < 150
    assert "bee2018:Flickr25k:43 rc=124" in (root / "logs" / "gpu3.status").read_text()


def test_signal_is_124_and_recorded(tmp_path, env, copy):
    root = tmp_path / "root"
    env["SHIM_SLEEP"] = "300"
    p = subprocess.Popen(["bash", copy["script"], str(root), "-", copy["sha"], "3=bee2018:Flickr25k:43,bee2021:Flickr25k:44"],
                         env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    st = root / "logs" / "gpu3.status"
    for _ in range(300):
        if st.exists() and "stage1 argv" in st.read_text():
            break
        time.sleep(0.2)
    time.sleep(1.0)
    p.send_signal(signal.SIGTERM)
    rc = p.wait(timeout=60)
    assert rc == 124
    s = st.read_text()
    assert "rc=interrupted_TERM" in s and "not_started_cells=bee2021:Flickr25k:44" in s
    rs = (root / "logs" / "run.status").read_text()
    assert "run interrupted by TERM" in rs and "run done rc=124" in rs


def test_manifest_changed_during_run_is_7_at_end(tmp_path, env, copy):
    root = tmp_path / "root"
    env["SHIM_TRAIN_RC"] = "0"                                 # trainer 'succeeds' without output -> rc 3 (no selection.json)
    copy["pinned"].write_text("changed\n")                     # the pinned file differs: the start check must refuse
    p = run([root, "-", copy["sha"], "3=bee2018:Flickr25k:43"], env, script=copy["script"])
    assert p.returncode == 7 and "exec_manifest_start=MISMATCH" in (root / "logs" / "run.status").read_text()


def test_no_selection_is_3(tmp_path, env, copy):
    root = tmp_path / "root"
    env["SHIM_TRAIN_RC"] = "0"
    p = run([root, "-", copy["sha"], "3=bee2018:Flickr25k:43"], env, script=copy["script"])
    assert p.returncode == 3 and "bee2018:Flickr25k:43 rc=3" in (root / "logs" / "gpu3.status").read_text()
