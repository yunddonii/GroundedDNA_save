"""Incident 2026-11-25 (entry 1 of the approved extraction, CPD coco s42): the loader stores ABSOLUTE image paths
(root + "/" + train.txt path) while the annotations hold train.txt RELATIVE paths; check_internal compared them raw and
failed at all 1000 query positions. These fixtures use the REAL producer format (copied from the failed npz's first
rows, read-only, and reconstructed with the same root string) against train.txt."""
import os
import subprocess

import numpy as np
import pytest

import sr_axes as AX
import sr_data as D
import sr_score as SC

SRC = os.environ.get("SR_SRC", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
FAILED_NPZ = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/out/codes/CPD_coco_s42.npz"
# literal first two q_paths / q_rows of FAILED_NPZ (the real loader format)
REAL_Q_PATHS = ["/home/yschoi/GroundedDNA/dataset/MSCOCO/images/train2014/COCO_train2014_000000440877.jpg",
                "/home/yschoi/GroundedDNA/dataset/MSCOCO/images/train2014/COCO_train2014_000000390675.jpg"]
REAL_Q_ROWS = [0, 3]


@pytest.fixture(scope="module")
def coco_paths():
    return D.train_split("coco")[0]


@pytest.fixture(scope="module")
def nus_axes():
    return AX.build_axes("nus", with_captions=False)


def _abs(ds, rel):
    return D.DS_ROOT[ds] + "/" + rel


def _pop(paths_rel, ds, q, g, absolute=True):
    f = (lambda r: _abs(ds, r)) if absolute else (lambda r: r)
    return {"q_rows": np.asarray(q), "g_rows": np.asarray(g),
            "q_paths": np.asarray([f(paths_rel[i]) for i in q]), "g_paths": np.asarray([f(paths_rel[i]) for i in g])}


def test_literal_sample_is_the_real_producer_format(coco_paths):
    assert [_abs("coco", coco_paths[r]) for r in REAL_Q_ROWS] == REAL_Q_PATHS
    if os.path.exists(FAILED_NPZ):                            # read-only comparison with the failed output
        with np.load(FAILED_NPZ) as z:
            assert [str(x) for x in z["q_paths"][:2]] == REAL_Q_PATHS
            assert z["q_rows"][:2].tolist() == REAL_Q_ROWS


def test_real_format_1000_queries_passes(coco_paths):
    z = _pop(coco_paths, "coco", np.arange(1000), np.arange(1000, 2000))
    q, g = SC.check_internal(z, coco_paths, D.DS_ROOT["coco"], "CPD_s42")
    assert q.tolist() == list(range(1000)) and g.tolist() == list(range(1000, 2000))


def test_real_literal_rows_pass(coco_paths):
    z = {"q_rows": np.asarray(REAL_Q_ROWS), "q_paths": np.asarray(REAL_Q_PATHS),
         "g_rows": np.asarray([1, 2]), "g_paths": np.asarray([_abs("coco", coco_paths[1]), _abs("coco", coco_paths[2])])}
    q, g = SC.check_internal(z, coco_paths, D.DS_ROOT["coco"])
    assert q.tolist() == REAL_Q_ROWS and g.tolist() == [1, 2]


@pytest.mark.parametrize("bad,msg", [
    ("/home/yschoi/gdna_textdiag/dataset/MSCOCO/images/train2014/COCO_train2014_000000440877.jpg", "outside the dataset root"),
    ("/data/yschoi/GroundedDNA/dataset/MSCOCO/images/train2014/COCO_train2014_000000440877.jpg", "outside the dataset root"),
    ("/home/yschoi/GroundedDNA/dataset/MSCOCOX/images/train2014/COCO_train2014_000000440877.jpg", "outside the dataset root"),
    ("/home/yschoi/GroundedDNA/dataset/MSCOCO", "outside the dataset root"),
    ("/home/yschoi/GroundedDNA/dataset/MSCOCO/../NUSWIDE/images/x.jpg", "escapes the dataset root"),
    ("/home/yschoi/GroundedDNA/dataset/MSCOCO/images//train2014/COCO_train2014_000000440877.jpg", "escapes the dataset root"),
])
def test_bad_roots_refused(coco_paths, bad, msg):
    z = _pop(coco_paths, "coco", [0, 3], [1, 2])
    z["q_paths"] = np.asarray([bad, z["q_paths"][1]])
    with pytest.raises(SC.PopulationError, match=msg):
        SC.check_internal(z, coco_paths, D.DS_ROOT["coco"])


def test_one_character_different_path_refused(coco_paths):
    z = _pop(coco_paths, "coco", [0, 3], [1, 2])
    p = str(z["q_paths"][0])
    z["q_paths"] = np.asarray([p[:-5] + ("8" if p[-5] != "8" else "9") + p[-4:], z["q_paths"][1]])
    with pytest.raises(SC.PopulationError, match="disagree at 1 positions"):
        SC.check_internal(z, coco_paths, D.DS_ROOT["coco"])


def test_wrong_dataset_root_refused(coco_paths):
    z = _pop(coco_paths, "coco", [0, 3], [1, 2])
    with pytest.raises(SC.PopulationError, match="outside the dataset root"):
        SC.check_internal(z, coco_paths, D.DS_ROOT["nus"])


def test_real_format_swapped_order_refused(nus_axes):
    paths = nus_axes["_paths"]
    a = _pop(paths, "nus", np.arange(0, 40), np.arange(100, 400))
    q = np.arange(0, 40)
    q[[3, 7]] = q[[7, 3]]
    b = _pop(paths, "nus", q, np.arange(100, 400))
    with pytest.raises(SC.PopulationError, match="different order"):
        SC.check_same_population({"a": a, "b": b}, paths, D.DS_ROOT["nus"])


def test_mixed_formats_same_population(nus_axes):
    paths = nus_axes["_paths"]
    a = _pop(paths, "nus", np.arange(0, 40), np.arange(100, 400), absolute=True)
    b = _pop(paths, "nus", np.arange(0, 40), np.arange(100, 400), absolute=False)
    assert SC.check_same_population({"a": a, "b": b}, paths, D.DS_ROOT["nus"])


def _full_npz(axes, absolute, seed=0):
    paths = axes["_paths"]
    lab = axes["_labels"]
    q, g = np.arange(0, 40), np.arange(100, 400)
    dna = np.random.default_rng(seed).integers(0, 4, (lab.shape[0], 15)).astype(np.int8)
    z = _pop(paths, "nus", q, g, absolute)
    z.update(q_dna=dna[q], g_dna=dna[g], q_slot=dna[q].reshape(-1, 5, 3), g_slot=dna[g].reshape(-1, 5, 3),
             q_labels=lab[q], g_labels=lab[g])
    return z


def test_score_model_identical_for_absolute_and_relative(nus_axes):
    ra, _ = SC.score_model("nus", nus_axes, _full_npz(nus_axes, True))
    rr, _ = SC.score_model("nus", nus_axes, _full_npz(nus_axes, False))
    assert ra == rr


def test_compat_cli_real_format(tmp_path, nus_axes):
    good = tmp_path / "good.npz"
    np.savez(good, **_full_npz(nus_axes, True))
    r = subprocess.run([PY, os.path.join(SRC, "sr_score.py"), "--dataset", "nus", "--codes", f"m={good}", "--compat",
                        "--out", str(tmp_path / "good.json")], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    z = _full_npz(nus_axes, True)
    z["q_paths"] = np.asarray([p.replace("/GroundedDNA/", "/gdna_textdiag/") for p in z["q_paths"]])
    bad = tmp_path / "bad.npz"
    np.savez(bad, **z)
    r = subprocess.run([PY, os.path.join(SRC, "sr_score.py"), "--dataset", "nus", "--codes", f"m={bad}", "--compat",
                        "--out", str(tmp_path / "bad.json")], capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "outside the dataset root" in r.stderr
