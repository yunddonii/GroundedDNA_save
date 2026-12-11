"""Tests for the SR v2.2 entry v2 (sr_score_v22.py) and the train-only axis builder (sr_axes_v22.py), 2026-12-11.

Supervision findings SR22-TRAIN-ONLY-FULL-ENTRY and SR22-OUTPUT-PROVENANCE. The scorer main is replaced by small fake mains
(the frozen sr_score.main is exercised once, for real, by the Flickr e009 s42 entry check). Run inside bwrap with every
setting1 test.txt / database.txt replaced by an unreadable file. SRV22_DIR points the tests at a copy (mutation battery).
"""
import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

OFFICIAL = [f"/home/yschoi/GroundedDNA/dataset/{d}/setting1/{f}" for d in ("MSCOCO", "NUSWIDE", "Flickr25k")
            for f in ("test.txt", "database.txt")]
SANDBOXED = all(os.path.isfile(p) and not os.access(p, os.R_OK) and os.stat(p).st_size == 0 for p in OFFICIAL)
if not SANDBOXED:
    pytest.exit("refusing to run outside run_sandboxed.sh (official split files are readable)", returncode=5)
SRDIR = os.environ.get("SRV22_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, SRDIR)
import sr_axes as AX  # noqa: E402

FROZEN_BUILD = AX.build_axes          # captured before any install()
import sr_data as D  # noqa: E402

FROZEN_OFFICIAL = {n: getattr(D, n) for n in ("official_paths", "official_query_paths", "official_db_only_paths", "_split_paths")}
import sr_axes_v22 as AV  # noqa: E402
import sr_contract_v22 as C  # noqa: E402
import sr_score_v22 as E  # noqa: E402

assert os.path.dirname(os.path.abspath(E.__file__)) == os.path.abspath(SRDIR), (E.__file__, SRDIR)
PY = sys.executable
FLICKR_TRAIN_SHA = "16320e1b7afb0b8ec138e26ad2aa3348bc09a733332ce2354122c1f2b7c47108"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def frozen_parser():
    """Same options as the frozen sr_score.main parser (allow_abbrev default True, last --out wins)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("coco", "nus", "flickr"))
    ap.add_argument("--codes", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compat", action="store_true")
    ap.add_argument("--expect", type=float, default=None)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--clip_kmeans", default=None)
    return ap


def perq_of(out):
    return os.path.splitext(out)[0] + "_perquery.npz"


class Calls:
    def __init__(self):
        self.n = 0


def fake_success(calls=None, dataset_written=None, write_perq=True, build=True, replace_out=False):
    def main():
        if calls is not None:
            calls.n += 1
        a = frozen_parser().parse_args()
        if build:
            ax = AX.build_axes(a.dataset)        # the installed builder
            assert len(ax["_paths"]) == D.N_TRAIN[a.dataset]
        if replace_out:
            os.unlink(a.out)
        with open(a.out, "w") as f:
            json.dump({"dataset": dataset_written or a.dataset, "inputs": {}, "models": {"X": {"n_query": 1}}}, f)
        if write_perq:
            np.savez(perq_of(a.out), **{"X::k": np.zeros(2)})
    return main


def fake_argparse_error():
    raise SystemExit(2)


def fake_crash_after_write():
    a = frozen_parser().parse_args()
    with open(a.out, "w") as f:
        json.dump({"dataset": a.dataset, "models": {}}, f)
    raise RuntimeError("crash after writing out")


def fake_compat(code):
    def main():
        a = frozen_parser().parse_args()
        with open(a.out, "w") as f:
            json.dump({"dataset": a.dataset, "inputs": {}, "compat": {"pass": code == 0}}, f)
        sys.exit(code)
    return main


def fake_reads_official():
    a = frozen_parser().parse_args()
    D.official_paths(a.dataset)
    with open(a.out, "w") as f:
        json.dump({"dataset": a.dataset, "models": {}}, f)


def argv_for(out, ds="flickr", extra=()):
    return ["--dataset", ds, "--codes", "M=/nonexistent/m.npz", "--out", out, *extra]


def snapshot(d):
    return {n: (os.lstat(os.path.join(d, n)).st_ino, sha(os.path.join(d, n))) for n in sorted(os.listdir(d))}


# ---------------------------------------------------------------- argv resolution
@pytest.mark.parametrize("argv,out", [
    (["--dataset", "flickr", "--codes", "a=b.npz", "--out", "x.json"], "x.json"),
    (["--dataset=flickr", "--codes=a=b.npz", "--out=x.json", "--compat", "--expect", "0.7"], "x.json"),
])
def test_resolve_accepts_exact_options(argv, out):
    assert E.resolve_args(argv)[0] == out


@pytest.mark.parametrize("argv", [
    ["--dataset", "flickr", "--codes", "a=b", "--out", "x.json", "--out", "y.json"],
    ["--dataset", "flickr", "--codes", "a=b", "--out", "x.json", "--out=y.json"],
    ["--dataset", "flickr", "--codes", "a=b", "--o", "x.json"],
    ["--dataset", "flickr", "--codes", "a=b", "--ou", "x.json"],
    ["--dataset", "flickr", "--codes", "a=b", "--o=x.json"],
    ["--dataset", "flickr", "--codes", "a=b", "--out", "x.json", "-h"],
    ["--dataset", "flickr", "--codes", "a=b", "--out", "x.json", "--help"],
    ["--dataset", "flickr", "--codes", "a=b", "--out", "x.json", "--he"],
    ["--dataset", "flickr", "--codes", "a=b", "--out", "x.json", "--"],
    ["--dataset", "flickr", "--codes", "a=b"],
    ["--dataset", "flickr", "--codes", "a=b", "--out"],
    ["--dataset", "flickr", "--codes", "a=b", "--out", "x.txt"],
    ["--dataset", "flickr", "--codes", "a=b", "--out", "x.json", "stray"],
    ["--dataset", "flickr", "--codes", "a=b", "--outfile", "x.json"],
    ["--dataset", "flickr", "--dataset", "nus", "--codes", "a=b", "--out", "x.json"],
    ["--d", "flickr", "--codes", "a=b", "--out", "x.json"],
])
def test_resolve_refuses(argv):
    with pytest.raises(E.EntryRefused):
        E.resolve_args(argv)


# ---------------------------------------------------------------- refusals before scoring leave files untouched
@pytest.mark.parametrize("which", ["out", "perq", "side", "tmp"])
def test_existing_output_refused_before_scoring(tmp_path, which):
    out = str(tmp_path / "r.json")
    perq, side, tmp = E.output_paths(out)
    target = {"out": out, "perq": perq, "side": side, "tmp": tmp}[which]
    with open(target, "w") as f:
        f.write("keep")
    before, calls = snapshot(tmp_path), Calls()
    with pytest.raises(E.EntryRefused):
        E.run(argv_for(out), score_main=fake_success(calls))
    assert calls.n == 0 and snapshot(tmp_path) == before


def test_existing_output_dangling_link_refused(tmp_path):
    out = str(tmp_path / "r.json")
    os.symlink(str(tmp_path / "nowhere.json"), out)
    calls = Calls()
    with pytest.raises(E.EntryRefused):
        E.run(argv_for(out), score_main=fake_success(calls))
    assert calls.n == 0 and os.path.islink(out) and not os.path.exists(str(tmp_path / "nowhere.json"))


@pytest.mark.parametrize("flag", ["-h", "--help", "--h"])
def test_help_with_existing_out_unchanged(tmp_path, flag):
    out = str(tmp_path / "r.json")
    with open(out, "w") as f:
        f.write("keep")
    before, calls = snapshot(tmp_path), Calls()
    with pytest.raises(E.EntryRefused):
        E.run(argv_for(out, extra=(flag,)), score_main=fake_success(calls))
    assert calls.n == 0 and snapshot(tmp_path) == before


@pytest.mark.parametrize("flag", ["-h", "--help", "--h"])
def test_help_without_existing_out_refused_nothing_written(tmp_path, flag):
    out = str(tmp_path / "r.json")
    calls = Calls()
    with pytest.raises(E.EntryRefused):
        E.run(argv_for(out, extra=(flag,)), score_main=fake_success(calls))
    assert calls.n == 0 and os.listdir(tmp_path) == []


def test_duplicate_out_refused_nothing_written(tmp_path):
    a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
    calls = Calls()
    with pytest.raises(E.EntryRefused):
        E.run(argv_for(a, extra=("--out", b)), score_main=fake_success(calls))
    assert calls.n == 0 and os.listdir(tmp_path) == []


# ---------------------------------------------------------------- failures: no sidecar
def test_argparse_error_no_sidecar_claim_removed(tmp_path):
    out = str(tmp_path / "r.json")
    assert E.run(argv_for(out), score_main=fake_argparse_error) == 2
    assert os.listdir(tmp_path) == []


def test_crash_after_write_no_sidecar_out_kept(tmp_path):
    out = str(tmp_path / "r.json")
    assert E.run(argv_for(out), score_main=fake_crash_after_write) == 1
    assert sorted(os.listdir(tmp_path)) == ["r.json"] and os.path.getsize(out) > 0


def test_wrong_dataset_no_sidecar(tmp_path):
    out = str(tmp_path / "r.json")
    assert E.run(argv_for(out), score_main=fake_success(dataset_written="nus")) == 3
    assert not os.path.lexists(out + ".contract.json")


def test_missing_perquery_no_sidecar(tmp_path):
    out = str(tmp_path / "r.json")
    assert E.run(argv_for(out), score_main=fake_success(write_perq=False)) == 3
    assert not os.path.lexists(out + ".contract.json")


def test_replaced_out_inode_no_sidecar(tmp_path):
    out = str(tmp_path / "r.json")
    assert E.run(argv_for(out), score_main=fake_success(replace_out=True)) == 3
    assert not os.path.lexists(out + ".contract.json")


def test_no_build_no_admission_no_sidecar(tmp_path):
    out = str(tmp_path / "r.json")
    assert E.run(argv_for(out), score_main=fake_success(build=False)) == 3
    assert not os.path.lexists(out + ".contract.json")


def test_scorer_reading_official_fails(tmp_path):
    out = str(tmp_path / "r.json")
    assert E.run(argv_for(out), score_main=fake_reads_official) == 1
    assert not os.path.lexists(out + ".contract.json")


def test_compat_exit1_no_sidecar(tmp_path):
    out = str(tmp_path / "r.json")
    assert E.run(argv_for(out, extra=("--compat",)), score_main=fake_compat(1)) == 1
    assert sorted(os.listdir(tmp_path)) == ["r.json"]


# ---------------------------------------------------------------- success: sidecar bound to the new output
def test_success_sidecar_bound(tmp_path):
    out = str(tmp_path / "r.json")
    assert E.run(argv_for(out), score_main=fake_success()) == 0
    side = json.load(open(out + ".contract.json"))
    assert sorted(os.listdir(tmp_path)) == ["r.json", "r.json.contract.json", "r_perquery.npz"]
    assert side["output"]["sha256"] == sha(out) and side["output"]["inode"] == os.lstat(out).st_ino
    assert side["perquery"]["sha256"] == sha(perq_of(out))
    assert side["dataset"] == "flickr" and side["mode"] == "score" and side["contract_state"] == "v2.2"
    assert side["train_admission"]["train_txt_sha256"] == FLICKR_TRAIN_SHA
    assert side["entry"]["sha256"] == sha(E.__file__) and side["adapter"]["sha256"] == sha(AV.__file__)
    assert side["contract_module"]["sha256"] == sha(C.__file__)
    assert side["frozen_scorer_sha256"]["sr_axes"] == AV.FROZEN_SR_AXES_SHA
    assert side["scorer_main_replaced_for_test"] is True


def test_sidecar_never_overwrites_a_racing_file(tmp_path):
    out = str(tmp_path / "r.json")
    inner = fake_success()

    def main():
        inner()
        with open(out + ".contract.json", "w") as f:
            f.write("intruder")
    assert E.run(argv_for(out), score_main=main) == 3
    assert open(out + ".contract.json").read() == "intruder" and not os.path.lexists(out + ".contract.json.tmp")


def test_compat_exit0_sidecar(tmp_path):
    out = str(tmp_path / "r.json")
    assert E.run(argv_for(out, extra=("--compat",)), score_main=fake_compat(0)) == 0
    side = json.load(open(out + ".contract.json"))
    assert side["mode"] == "compat" and side["perquery"] is None and side["output"]["sha256"] == sha(out)


# ---------------------------------------------------------------- traps and admission
def test_official_readers_trapped_after_install():
    AV.install()
    for n in FROZEN_OFFICIAL:
        with pytest.raises(RuntimeError, match="forbidden"):
            getattr(D, n)("flickr") if n != "_split_paths" else D._split_paths("flickr", "test.txt")
    assert AX.build_axes is AV.build_axes_train_only


def test_admission_accepts_real_train():
    rec = AV.admit_train_split("flickr")
    assert rec["train_txt_sha256"] == FLICKR_TRAIN_SHA and rec["rows"] == 5000


def test_admission_refuses_wrong_sha(monkeypatch):
    bad = dict(AV.TRAIN_ADMISSION["flickr"], sha256="0" * 64)
    monkeypatch.setitem(AV.TRAIN_ADMISSION, "flickr", bad)
    with pytest.raises(RuntimeError, match="not the admitted"):
        AV.build_axes_train_only("flickr")


def test_admission_refuses_changed_train_bytes(monkeypatch, tmp_path):
    root = tmp_path / "dataset"
    (root / "Flickr25k" / "setting1").mkdir(parents=True)
    src = os.path.join(D.SETTING1["flickr"], "train.txt")
    data = open(src, "rb").read()
    (root / "Flickr25k" / "setting1" / "train.txt").write_bytes(data[:-1] + (b"0" if data[-1:] != b"0" else b"1"))
    monkeypatch.setattr(D, "DATASET_ROOT", str(root))
    monkeypatch.setitem(D.SETTING1, "flickr", str(root / "Flickr25k" / "setting1"))
    with pytest.raises(RuntimeError, match="not the admitted"):
        AV.build_axes_train_only("flickr")


def test_admission_refuses_changed_evidence(monkeypatch):
    ev = dict(AV.ADMISSION_EVIDENCE)
    k = sorted(ev)[0]
    ev[k] = "f" * 64
    monkeypatch.setattr(AV, "ADMISSION_EVIDENCE", ev)
    with pytest.raises(RuntimeError, match="evidence changed"):
        AV.admit_train_split("flickr")


# ---------------------------------------------------------------- the builder is the frozen body minus one assertion
def _func_src(path, name):
    src = open(path).read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return src.splitlines()[fn.body[0].end_lineno:fn.end_lineno]   # after the docstring


def test_builder_source_is_frozen_body_minus_official_assert():
    frozen = [x for x in _func_src(AX.__file__, "build_axes") if "official_paths" not in x]
    adapt = [x for x in _func_src(AV.__file__, "build_axes_train_only")
             if "admit_train_split" not in x and 'TRAIN_ADMISSION[ds]["rows"]' not in x]
    norm = [x.replace("AX.caption_axes", "caption_axes").replace("AX._to_matrix", "_to_matrix").replace("AX.PROVISIONAL", "PROVISIONAL")
            for x in adapt]
    assert norm == frozen
    removed = [x for x in _func_src(AX.__file__, "build_axes") if "official_paths" in x]
    assert removed == ['    assert not (set(paths) & D.official_paths(ds)), "train split overlaps official rows"']


@pytest.mark.parametrize("ds", ["flickr", "nus", "coco"])
def test_builder_axes_equal_frozen_with_stubbed_overlap(ds, monkeypatch):
    """Comparison only: the frozen builder runs with official_paths stubbed to an empty set (no official read)."""
    C.apply()
    monkeypatch.setattr(D, "official_paths", lambda _ds: set())
    a = FROZEN_BUILD(ds)
    monkeypatch.setattr(D, "official_paths", AV._official_trap)
    b = AV.build_axes_train_only(ds)
    assert sorted(a) == sorted(b) and a["_paths"] == b["_paths"] and np.array_equal(a["_labels"], b["_labels"])
    for k in a:
        if k.startswith("_"):
            continue
        assert a[k]["vocab"] == b[k]["vocab"] and a[k]["provisional"] == b[k]["provisional"], k
        assert a[k]["M"].dtype == b[k]["M"].dtype and np.array_equal(a[k]["M"], b[k]["M"]), k


# ---------------------------------------------------------------- CLI: refusal exits 4 and writes nothing
@pytest.mark.parametrize("extra", [("-h",), ("--out", "dup.json")])
def test_cli_refusal_exit4(tmp_path, extra):
    out = str(tmp_path / "r.json")
    r = subprocess.run([PY, "-I", "-B", E.__file__, *argv_for(out, extra=extra)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 4, r.stderr
    assert "refused before scoring" in r.stderr and os.listdir(tmp_path) == []
