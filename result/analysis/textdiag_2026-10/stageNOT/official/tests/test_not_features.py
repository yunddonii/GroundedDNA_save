"""(2026-12-03, NOT official) Tests of not_features.py on SYNTHETIC fixtures (tiny PNG images, synthetic setting1 lists and cache under
tmp). The CLIP backbone is replaced by a FAKE deterministic backend (tf, glob_fn) here: these tests check the gate logic and the output
layout; the real feature definition is checked by the in-run positive control (and test_real_backend_wiring checks the wiring).
Covers: PC pass; PC FAIL on one perturbed cache row (exit 1, pass false); v2: pc_check refuses a nonfinite reference / extracted row /
computed statistic with a stated reason, and a NaN cache row fails the PC and blocks official; official refuses without a passing PC, with another dataset's PC,
with a PC from another tool version; official layout (query then database, unique relpaths, CachedFeatureDataset of the frozen off_dev
tree reads it, features equal the backend's); existing output refused; relpath guard.
Run: PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider --basetemp <scratch> official/tests/test_not_features.py
"""
import inspect
import json
import os
import sys
from argparse import Namespace

import numpy as np
import pytest
import torch
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import not_features as F  # noqa: E402

DS = "Flickr25k"
W = np.random.default_rng(5).standard_normal((48, 512)).astype(np.float32)


def fake_backend(device):
    def tf(img):
        return torch.from_numpy(np.asarray(img.resize((4, 4)), dtype=np.float32).transpose(2, 0, 1).copy() / 255.0)

    def glob_fn(pix):
        return torch.from_numpy((pix.flatten(1).numpy() @ W)).half().float().numpy()
    return tf, glob_fn, {"fake": True}


def direct(remote, relpaths):
    tf, g, _ = fake_backend("cpu")
    return np.concatenate([g(tf(Image.open(F.remote_path(DS, r, remote)).convert("RGB"))[None]) for r in relpaths]).astype(np.float16)


@pytest.fixture()
def fx(tmp_path):
    rng = np.random.default_rng(11)
    remote = tmp_path / "remote"; (remote / DS / "images").mkdir(parents=True)
    root = tmp_path / "dsroot"; (root / DS / "setting1").mkdir(parents=True)
    names = {"train": [f"images/tr_{i}.png" for i in range(20)], "test": [f"images/te_{i}.png" for i in range(5)],
             "database": [f"images/db_{i}.png" for i in range(11)] + ["images/te_0.png"]}      # one query image also in the database
    for split, rel in names.items():
        with open(root / DS / "setting1" / f"{split}.txt", "w") as f:
            for r in rel:
                if not (remote / DS / r).exists():
                    Image.fromarray(rng.integers(0, 256, (8, 8, 3)).astype(np.uint8)).save(remote / DS / r)
                lab = rng.integers(0, 2, 24); f.write(r + " " + " ".join(map(str, lab)) + "\n")
    cache = tmp_path / "cache"; cache.mkdir()
    json.dump(names["train"], open(cache / "image_ids.json", "w")); np.save(cache / "visual_global.f16.npy", direct(str(remote), names["train"]))
    return {"remote": str(remote), "root": str(root), "cache": str(cache), "tmp": tmp_path, "names": names}


def pc(fx, out, rows=8):
    a = Namespace(dataset=DS, out=str(out), rows=rows, batch=4, workers=0)
    return F.mode_pc(a, backend=fake_backend, ds_root=fx["root"], cache=fx["cache"], remote=fx["remote"])


def official(fx, pcp, out_dir):
    a = Namespace(dataset=DS, pc=str(pcp), out_dir=str(out_dir), batch=4, workers=0)
    return F.mode_official(a, backend=fake_backend, ds_root=fx["root"], remote=fx["remote"])


def test_pc_pass(fx):
    assert pc(fx, fx["tmp"] / "pc.json") == 0
    r = json.load(open(fx["tmp"] / "pc.json"))
    assert r["pass"] and r["check"]["max_abs"] == 0.0 and r["check"]["rows"] == 8 and r["tool_sha256"] == F.sha(F.__file__)


def test_pc_fail_closed(fx):
    vg = np.load(os.path.join(fx["cache"], "visual_global.f16.npy")); vg[np.arange(20)] = vg[np.arange(20)] * np.float16(1.01)
    np.save(os.path.join(fx["cache"], "visual_global.f16.npy"), vg)
    assert pc(fx, fx["tmp"] / "pc.json", rows=20) == 1
    r = json.load(open(fx["tmp"] / "pc.json"))
    assert r["pass"] is False and r["check"]["n_rows_over_abs"] > 0
    with pytest.raises(SystemExit, match="no passing feature positive control"):
        official(fx, fx["tmp"] / "pc.json", fx["tmp"] / "feat")
    assert not (fx["tmp"] / "feat").exists()


def _pair(rows=2):
    g = np.random.default_rng(3).standard_normal((rows, 512)).astype(np.float16)
    return g, g.copy()


def test_pc_check_finite_equal_passes():
    g, r = _pair()
    c = F.pc_check(g, r)
    assert c["pass"] is True and c["fail_reason"] is None and all(c["finite"].values())
    assert c["max_abs"] == 0.0 and c["n_rows_over_abs"] == 0 and c["n_rows_under_cos"] == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_pc_check_refuses_nonfinite_reference(bad):
    g, r = _pair(); r[1, 7] = bad
    c = F.pc_check(g, r)
    assert c["pass"] is False and c["finite"]["reference"] is False and c["finite"]["got"] is True
    assert "nonfinite reference" in c["fail_reason"]


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_pc_check_refuses_nonfinite_got(bad):
    g, r = _pair(); g[0, 3] = bad
    c = F.pc_check(g, r)
    assert c["pass"] is False and c["finite"]["got"] is False and "nonfinite got" in c["fail_reason"]


def test_pc_check_refuses_nonfinite_statistics_from_finite_inputs():
    # finite float32 inputs whose difference / norm overflow: the statistics, not the inputs, are nonfinite
    g = np.full((2, 512), 3e38, dtype=np.float32); r = -g
    assert np.isfinite(g).all() and np.isfinite(r).all()
    c = F.pc_check(g, r)
    assert c["pass"] is False and c["finite"]["got"] and c["finite"]["reference"]
    assert c["finite"]["row_max_abs"] is False and "nonfinite row_max_abs" in c["fail_reason"]


def test_pc_nan_cache_row_fails_closed_and_official_refuses(fx):
    # the whole path: one NaN in a sampled cache row -> mode_pc exit 1, pass false with the reason, official refuses
    vg = np.load(os.path.join(fx["cache"], "visual_global.f16.npy")); vg[4, 10] = np.float16(np.nan)
    np.save(os.path.join(fx["cache"], "visual_global.f16.npy"), vg)
    assert pc(fx, fx["tmp"] / "pc.json", rows=20) == 1
    r = json.load(open(fx["tmp"] / "pc.json"))
    assert r["pass"] is False and r["check"]["finite"]["reference"] is False and "nonfinite reference" in r["check"]["fail_reason"]
    with pytest.raises(SystemExit, match="no passing feature positive control"):
        official(fx, fx["tmp"] / "pc.json", fx["tmp"] / "feat")
    assert not (fx["tmp"] / "feat").exists()


def test_pc_missing_cache_row_fails(fx):
    json.dump(fx["names"]["train"][:-5], open(os.path.join(fx["cache"], "image_ids.json"), "w"))
    np.save(os.path.join(fx["cache"], "visual_global.f16.npy"), direct(fx["remote"], fx["names"]["train"][:-5]))
    assert pc(fx, fx["tmp"] / "pc.json", rows=20) == 1 and json.load(open(fx["tmp"] / "pc.json"))["missing_in_cache"]


@pytest.mark.parametrize("field,value", [("dataset", "NUSWIDE"), ("tool_sha256", "0" * 64), ("mode", "official")])
def test_official_refuses_foreign_pc(fx, field, value):
    pc(fx, fx["tmp"] / "pc.json"); r = json.load(open(fx["tmp"] / "pc.json")); r[field] = value
    json.dump(r, open(fx["tmp"] / "pc2.json", "w"))
    with pytest.raises(SystemExit, match="no passing feature positive control"):
        official(fx, fx["tmp"] / "pc2.json", fx["tmp"] / "feat")


def test_official_layout_and_trainer_dataset(fx):
    pc(fx, fx["tmp"] / "pc.json")
    assert official(fx, fx["tmp"] / "pc.json", fx["tmp"] / "feat") == 0
    fd = fx["tmp"] / "feat"; meta = json.load(open(fd / "meta.json")); ids = json.load(open(fd / "image_ids.json"))
    n = fx["names"]
    assert ids == n["test"] + n["database"][:-1] and meta["N"] == 16 and meta["n_query"] == 5 and meta["n_database"] == 12
    assert meta["n_shared_query_database"] == 1 and not (fx["tmp"] / "feat.partial").exists()
    vg = np.load(fd / "visual_global.f16.npy"); assert vg.dtype == np.float16 and np.array_equal(vg, direct(fx["remote"], ids))
    sys.path.insert(0, "/home/yschoi/gdna_native_off_dev")
    from baseline.base_model import CachedFeatureDataset
    for mode, rel in (("test", n["test"]), ("database", n["database"])):
        d = CachedFeatureDataset(DS, "setting1", mode, fx["root"], str(fd))
        assert d.paths == rel and np.array_equal(np.asarray(d.visual_global[d.rows]), direct(fx["remote"], rel))
    with pytest.raises(SystemExit, match="exists"):
        official(fx, fx["tmp"] / "pc.json", fx["tmp"] / "feat")


def test_relpath_guard():
    with pytest.raises(ValueError):
        F.remote_path(DS, "../x.png")
    with pytest.raises(ValueError):
        F.remote_path(DS, "images/../../x.png")


def test_real_backend_wiring():
    src = inspect.getsource(F.real_backend)
    assert "DC.load_backbone(device)" in src and "DC.transform()" in src and "packed_features(bb, pix.to(device))[2].half()" in src
    assert F.PC_MAX_ABS == 2e-3 and F.PC_MIN_COS == 0.9999 and F.REMOTE == "/home/yschoi/remote_data_ailab"


def test_pc_refuses_existing_output(fx):
    assert pc(fx, fx["tmp"] / "pc.json") == 0
    with pytest.raises(SystemExit, match="exists"):
        pc(fx, fx["tmp"] / "pc.json")


def test_relpath_guard_prefix():
    with pytest.raises(ValueError):
        F.remote_path(DS, "other/x.png")


def test_backend_shape_refused(fx):
    def bad_backend(device):
        tf, g, ident = fake_backend(device)
        return tf, (lambda pix: g(pix)[:, :511]), ident
    with pytest.raises(RuntimeError, match="global feature shape"):
        F.mode_pc(Namespace(dataset=DS, out=str(fx["tmp"] / "pc.json"), rows=8, batch=4, workers=0), backend=bad_backend,
                  ds_root=fx["root"], cache=fx["cache"], remote=fx["remote"])
