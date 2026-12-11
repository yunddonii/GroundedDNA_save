"""run_srb.sh on a fake tree: a COPY of the real runner with only B= and PY= rewritten (every other line is the real one).
The fake python records its argv and writes the --out file (and a sidecar for extractions); FAIL_AT=<substring> makes the
matching step exit 1; BIG_AT=<substring> makes it write a large file (output cap)."""
import hashlib
import os
import subprocess

import pytest

REAL = os.environ.get("RUN_SRB", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "run_srb.sh"))
FAKE_PY = r'''#!/usr/bin/env bash
# fake interpreter: $1 = -I, $2 = script, then args
script=$(basename "$2"); shift 2
echo "$script $*" >> "$CALLS"
out=""; prev=""
for a in "$@"; do [ "$prev" = "--out" ] && out="$a"; prev="$a"; done
if [ -n "${FAIL_AT:-}" ] && [[ "$script $*" == *"$FAIL_AT"* ]]; then exit 1; fi
if [ -n "$out" ]; then
  if [ -n "${BIG_AT:-}" ] && [[ "$script $*" == *"$BIG_AT"* ]]; then head -c 300000000 /dev/zero > "$out"; else echo fake > "$out"; fi
  [[ "$out" == *.npz ]] && echo '{}' > "${out%.npz}.json"
fi
exit 0
'''


def make_tree(tmp_path):
    B = tmp_path / "stageSR" / "baseline"
    S = tmp_path / "stageSR"
    (B / "manifest").mkdir(parents=True)
    (B / "manifest" / "SRB_MANIFEST_s42.json").write_text("{}")
    pinned = B / "pinned.txt"
    pinned.write_text("x")
    (B / "PINS_SRB_s42.txt").write_text(f"{hashlib.sha256(b'x').hexdigest()}  {pinned}\n")
    spinned = S / "spinned.txt"
    spinned.write_text("y")
    (S / "SCORE_PINS_attempt2_20261125.txt").write_text(f"{hashlib.sha256(b'y').hexdigest()}  {spinned}\n")
    py = tmp_path / "fakepy"
    py.write_text(FAKE_PY)
    py.chmod(0o755)
    src = open(REAL).read()
    real_b = "B=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline\n"
    real_py = "PY=/home/yschoi/.conda/envs/dna_hashing/bin/python\n"
    assert src.count(real_b) == 1 and src.count(real_py) == 1
    src = src.replace(real_b, f"B={B}\n").replace(real_py, f"PY={py}\n")
    runner = tmp_path / "run_srb_copy.sh"
    runner.write_text(src)
    return B, S, runner


def run(runner, stage, tmp_path, **env):
    e = {**os.environ, "CALLS": str(tmp_path / "calls.txt"), **env}
    return subprocess.run(["bash", str(runner), stage], capture_output=True, text=True, env=e, timeout=300)


def calls(tmp_path):
    p = tmp_path / "calls.txt"
    return p.read_text().splitlines() if p.exists() else []


def test_copy_differs_from_the_real_runner_only_in_two_lines(tmp_path):
    B, S, runner = make_tree(tmp_path)
    a = open(REAL).read().splitlines()
    b = runner.read_text().splitlines()
    assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 2


def test_usage(tmp_path):
    B, S, runner = make_tree(tmp_path)
    assert run(runner, "bogus", tmp_path).returncode == 2


@pytest.mark.parametrize("which", ["srb", "sr"])
def test_broken_pins_stop_before_any_output(tmp_path, which):
    B, S, runner = make_tree(tmp_path)
    (B / "pinned.txt" if which == "srb" else S / "spinned.txt").write_text("tampered")
    r = run(runner, "regress", tmp_path)
    assert r.returncode == 3 and not (B / "out_s42").exists() and calls(tmp_path) == []


def test_existing_stage_dir_refused(tmp_path):
    B, S, runner = make_tree(tmp_path)
    (B / "out_s42" / "regress").mkdir(parents=True)
    r = run(runner, "regress", tmp_path)
    assert r.returncode == 4 and calls(tmp_path) == []


def test_extract14_runs_exactly_the_14_listed_rows(tmp_path):
    B, S, runner = make_tree(tmp_path)
    r = run(runner, "extract14", tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    c = calls(tmp_path)
    assert len(c) == 14 and all(x.startswith("srb_extract.py") for x in c)
    assert not any("--method oh --role final" in x for x in c)
    assert len(list((B / "out_s42" / "extract14").glob("*.npz"))) == 14


def test_stop_at_first_failure_no_retry(tmp_path):
    B, S, runner = make_tree(tmp_path)
    r = run(runner, "extract14", tmp_path, FAIL_AT="--method mls3rduh")
    assert r.returncode == 10
    c = calls(tmp_path)
    assert len(c) == 5 and "--method mls3rduh" in c[-1]
    assert len(list((B / "out_s42" / "extract14").glob("*.npz"))) == 4


def test_output_cap_stops(tmp_path):
    B, S, runner = make_tree(tmp_path)
    r = run(runner, "anchor", tmp_path, BIG_AT="--method oh --role final")
    assert r.returncode == 11 and len(calls(tmp_path)) == 1


def test_anchor_then_score_requires_complete_inputs(tmp_path):
    B, S, runner = make_tree(tmp_path)
    assert run(runner, "anchor", tmp_path).returncode == 0
    assert run(runner, "score", tmp_path).returncode == 13          # extract14 missing
    assert not (B / "out_s42" / "score").exists()                   # the refusal leaves nothing behind
    assert run(runner, "extract14", tmp_path).returncode == 0
    r = run(runner, "score", tmp_path)
    assert r.returncode == 0, r.stdout
    last = calls(tmp_path)[-1]
    assert last.startswith("srb_score.py") and last.count("--baseline") == 15 and "oh_final=" in last
