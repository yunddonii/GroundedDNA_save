"""(f6, 2026-12-03) Fixture helpers for the seed completion / launcher / lane-runner tests. Fake and synthetic only: nothing trains, no GPU is
touched, no lane is started. Formats come from the real writers:
  - launch(): the REAL launcher (PKG/launch_seed_lanes.sh), NON-dry-run, with stubbed nvidia-smi (GPU ids 70-75, idle), stubbed lslocks
    and a PATH-stubbed tmux that logs every call and starts nothing; ROSEED_STATE_DIR / ROSEED_RESULT point into the test directory.
    Three independent guards keep a real lane from starting: tmux resolves to the stub (asserted before the call), the GPU ids do not exist,
    and the state directory is the test's. Output: the real stored launch plan and, through the real tmux_local_run.sh, the real tmux .cmd.
  - lane_runner_copy(): a copy of the REAL lane runner whose only change is its WT / D paths (asserted), run with trivial python cells
    against a byte copy of the real SEED_EXEC_MANIFEST.json: real-format lane status lines.
  - build(): launch() + one lane-runner run per planned lane + tmux .status files in tmux_local_run.sh's format = a complete seeds dir."""
import json
import os
import shutil
import subprocess

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))           # this package (or its scratch copy)
REAL_SD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/seeds"
VERIFY = os.path.join(os.path.dirname(REAL_SD), "verify_ro_manifest.py")
CMD_MAN_REL = os.path.join("cmdgen_seeds_20261203", "RO_SEED_CMD_MANIFEST.json")
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
PATH_LINE = "WT=/home/yschoi/gdna_textdiag; D=$WT/result/analysis/textdiag_2026-10/stageRO/seeds"
TAGS = [e["tag"] for e in json.load(open(os.path.join(REAL_SD, CMD_MAN_REL)))["entries"]]


def stub_env(d, gpus=range(70, 76), busy=(), lslocks_rc=0, lslocks_missing=False):
    """stubs under d: nvidia-smi, lslocks, tmux (PATH). Returns (env, tmux_calls_log)."""
    os.makedirs(d, exist_ok=True)
    uu = {i: f"GPU-{i:08d}-aaaa-bbbb-cccc-0000000000{i:02d}" for i in gpus}
    gq = "\\n".join(f"{i}, {uu[i]}, 11" for i in gpus)
    aq = "\\n".join(f"{uu[i]}, 12345" for i in busy)
    nv = os.path.join(d, "nvsmi.sh")
    open(nv, "w").write("#!/usr/bin/env bash\ncase \"$1\" in --query-gpu*) printf '" + gq + "\\n' ;; --query-compute-apps*) printf '" + aq + "' ;; esac\n")
    lk = os.path.join(d, "lslocks.sh")
    open(lk, "w").write("#!/usr/bin/env bash\nprintf '/tmp/some-other.lock\\n'\nexit " + str(lslocks_rc) + "\n")
    bindir = os.path.join(d, "bin")
    os.makedirs(bindir, exist_ok=True)
    calls = os.path.join(d, "tmux_calls.log")
    tm = os.path.join(bindir, "tmux")
    state = os.path.join(d, "state")
    os.makedirs(state, exist_ok=True)
    # logs every call (and whether the stored plan already exists); starts nothing; 'ls' / 'has-session': no server / no session
    open(tm, "w").write("#!/usr/bin/env bash\necho \"$1 plan_exists=$([ -e " + state + "/SEED_LAUNCH_PLAN.json ] && echo 1 || echo 0) $*\" >> "
                        + calls + "\ncase \"$1\" in new-session) exit 0 ;; *) exit 1 ;; esac\n")
    for p in (nv, lk, tm):
        os.chmod(p, 0o755)
    res = os.path.join(d, "result")
    os.makedirs(res, exist_ok=True)
    env = {**os.environ, "ROSEED_NVSMI": nv, "ROSEED_LSLOCKS": os.path.join(d, "no-such-lslocks") if lslocks_missing else lk,
           "ROSEED_RESULT": res, "ROSEED_STATE_DIR": state, "PATH": bindir + os.pathsep + os.environ.get("PATH", ""),
           "PYTHONDONTWRITEBYTECODE": "1"}
    return env, calls


def guard(env, gpus):
    """refuse to run a NON-dry-run launcher unless all three guards hold"""
    assert shutil.which("tmux", path=env["PATH"]) == os.path.join(env["PATH"].split(os.pathsep)[0], "tmux")
    assert all(int(g) >= 70 for g in gpus.split(","))
    assert env["ROSEED_STATE_DIR"] != REAL_SD and os.path.isdir(env["ROSEED_STATE_DIR"])


def launch(d, gpus, dry=False, **kw):
    """run the real launcher; returns (rc, stdout + stderr, env, calls_path)"""
    env, calls = stub_env(d, **kw)
    if not dry:
        guard(env, gpus)
    r = subprocess.run(["bash", os.path.join(PKG, "launch_seed_lanes.sh"), gpus] + (["--dry-run"] if dry else []),
                       capture_output=True, text=True, timeout=600, env=env)
    return r.returncode, r.stdout + r.stderr, env, calls


def lane_runner_copy(base, seeds):
    """copy of the real lane runner with ONLY its WT / D paths changed; returns its path"""
    src = open(os.path.join(PKG, "run_ro_seed_lane.sh")).read()
    assert src.count(PATH_LINE) == 1
    wt = os.path.join(base, "wt")
    os.makedirs(wt, exist_ok=True)
    os.makedirs(os.path.join(base, "lanerunner"), exist_ok=True)
    p = os.path.join(base, "lanerunner", "run_ro_seed_lane.sh")
    open(p, "w").write(src.replace(PATH_LINE, f"WT={wt}; D={seeds}"))
    shutil.copy2(VERIFY, os.path.join(os.path.dirname(seeds), "verify_ro_manifest.py"))   # the runner reads $D/../verify_ro_manifest.py
    return p


def fake_cells(base, seeds, tags, script="import sys\nprint('fake cell')\n"):
    cell = os.path.join(base, "cell.py")
    open(cell, "w").write(script)
    cd = os.path.join(seeds, "cmdgen_seeds_20261203", "cmds")
    os.makedirs(cd, exist_ok=True)
    for t in tags:
        open(os.path.join(cd, f"{t}.cmd"), "w").write(f"python {cell}\n")


def run_lane(runner, gpu, name, cells, timeout=600):
    r = subprocess.run(["bash", runner, gpu, name] + cells, capture_output=True, text=True, timeout=timeout,
                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    return r.returncode, r.stdout + r.stderr


def wrapper_status(seeds, session, rc=0):
    open(os.path.join(seeds, "tmux", f"{session}.status"), "w").write(f"rc={rc}\nseconds=3\nend=2026-12-03 13:00:00\n")


def build(base, gpus="70,71"):
    """a complete fake seeds directory under base (returns its path): real plan + real tmux .cmd + real-format lane statuses"""
    rc, out, env, calls = launch(os.path.join(base, "launch"), gpus)
    assert rc == 0, out
    state = env["ROSEED_STATE_DIR"]
    seeds = os.path.join(base, "seeds")
    shutil.copytree(state, seeds)                                              # SEED_LAUNCH_PLAN.json + tmux/ro_seed_l<i>.cmd
    os.makedirs(os.path.join(seeds, "cmdgen_seeds_20261203"), exist_ok=True)
    shutil.copy2(os.path.join(REAL_SD, CMD_MAN_REL), os.path.join(seeds, CMD_MAN_REL))
    shutil.copy2(os.path.join(REAL_SD, "SEED_EXEC_MANIFEST.json"), os.path.join(seeds, "SEED_EXEC_MANIFEST.json"))
    runner = lane_runner_copy(base, seeds)
    fake_cells(base, seeds, TAGS)
    plan = json.load(open(os.path.join(seeds, "SEED_LAUNCH_PLAN.json")))
    for ln in plan["lanes"]:
        lrc, lout = run_lane(runner, ln["gpu"], ln["name"], [f"{c['tag']}:{c['timeout_s']}" for c in ln["cells"]])
        assert lrc == 0, lout
        wrapper_status(seeds, ln["session"], 0)
    return seeds


def read_lines(p):
    return open(p).read().splitlines()


def write_lines(p, lines):
    open(p, "w").write("\n".join(lines) + "\n")
