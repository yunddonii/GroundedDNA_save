"""(2026-12-03, NOT official) Tests of not_encode.py on a SYNTHETIC fixture (random features, own train / test / database lists; no real
data). Two real runs of the frozen gdna_native_off_dev trainer (bee2018, E* = 0, CPU, the driver's refit argv with the fixture paths):
  A  with --stop_before_test (the NOT refit; its checkpoint is the one the refusal tests use),
  B  flag off (the full refit that DOES build test / database and writes extract_query.npz / extract_db.npz itself).
Positive: not_encode's codes / paths / labels from B's checkpoint == B's own extraction (base_indices, image_paths, multi_hot_labels), i.e.
the codes the refit itself writes for that checkpoint. (Not A's checkpoint against B: CPU training on this fixture is not always
deterministic -- observed 2026-12-03 in 3 of 23 full runs of this fixture, epoch-0 loss 0.26200 vs 0.26109 -- so a cross-run comparison measures the
trainer's determinism, not not_encode; encoding B's checkpoint gave B's extraction exactly in that failing case.) Refusals: changed checkpoint bytes, changed record, record config mismatch, wrong row count;
main(): exclusive output, manifest sha, a GateError -> exit 2 without the final directory.
Run: PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider --basetemp <scratch> official/tests/test_not_encode.py
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, NOT)
import not_encode as N  # noqa: E402
import not_argv  # noqa: E402

PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
DS = "Flickr25k"


def _fixture(root):
    rng = np.random.default_rng(20261203)
    ds = os.path.join(root, "dsroot", DS, "setting1"); os.makedirs(ds)
    cache = os.path.join(root, "cache"); os.makedirs(cache)
    ids = []
    for split, k in {"train": 240, "test": 30, "database": 120}.items():
        with open(os.path.join(ds, f"{split}.txt"), "w") as f:
            for i in range(k):
                rel = f"images/{split}_{i:04d}.jpg"; ids.append(rel)
                lab = rng.integers(0, 2, 24); lab[rng.integers(0, 24)] = 1
                f.write(rel + " " + " ".join(str(int(x)) for x in lab) + "\n")
    json.dump(ids, open(os.path.join(cache, "image_ids.json"), "w"))
    np.save(os.path.join(cache, "visual_global.f16.npy"), rng.standard_normal((len(ids), 512)).astype(np.float16))
    return os.path.join(root, "dsroot"), cache


def _run(argv, cwd):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", GDNA_NATIVE_DNA_BASES="15", OMP_NUM_THREADS="8")
    env.pop("PYTHONPATH", None)
    p = subprocess.run([PY, "-B"] + [str(x) for x in argv[1:]], cwd=cwd, env=env, capture_output=True, text=True, timeout=1200)
    assert p.returncode == 0, p.stderr[-2000:]


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("enc")); dsroot, cache = _fixture(root)
    saved = (dict(not_argv.CACHE), not_argv.DS_ROOT)
    not_argv.CACHE[DS] = cache; not_argv.DS_ROOT = dsroot
    try:
        a_dir, b_dir = os.path.join(root, "A"), os.path.join(root, "B")
        argv_a = not_argv.refit_argv("bee2018", DS, 43, 0, a_dir)
        _run(argv_a, N.OFF)
        _run(argv_a[:-1][:argv_a.index("--out") + 1] + [b_dir] + argv_a[argv_a.index("--out") + 2:-1], N.OFF)   # same argv, flag off, out B
    finally:
        not_argv.CACHE.clear(); not_argv.CACHE.update(saved[0]); not_argv.DS_ROOT = saved[1]
    cfg = json.load(open(os.path.join(a_dir, "config.json")))
    ck = os.path.join(a_dir, "epoch_000.pth")
    rec = os.path.join(root, "endpoint.json")
    json.dump({"checkpoint": {"path": ck, "sha256": N.sha(ck)}, "epoch": 0, "effective_args": cfg}, open(rec, "w"))
    ep = {"method": "bee2018", "dataset": DS, "seed": 43, "run_tag": "bee2018_flickr25k_s43", "label": "DNA24-15", "epoch": 0,
          "checkpoint": ck, "checkpoint_sha256": N.sha(ck), "record": rec, "record_sha256": N.sha(rec)}
    meta = {"n_query": 30, "n_database": 120}
    ck_b = os.path.join(b_dir, "epoch_000.pth"); rec_b = os.path.join(root, "endpoint_B.json")
    json.dump({"checkpoint": {"path": ck_b, "sha256": N.sha(ck_b)}, "epoch": 0,
               "effective_args": json.load(open(os.path.join(b_dir, "config.json")))}, open(rec_b, "w"))
    ep_b = dict(ep, checkpoint=ck_b, checkpoint_sha256=N.sha(ck_b), record=rec_b, record_sha256=N.sha(rec_b))
    json.dump(meta, open(os.path.join(cache, "meta.json"), "w"))
    return {"root": root, "cache": cache, "A": a_dir, "B": b_dir, "ep": ep, "ep_b": ep_b, "meta": meta, "cfg": cfg}


@pytest.fixture(scope="module")
def tr():
    return N.load_trainer()


def test_flag_on_run_has_no_test_outputs(fx):
    assert sorted(os.listdir(fx["A"])) == ["config.json", "epoch_000.pth", "log.csv"]
    assert os.path.isfile(os.path.join(fx["B"], "extract_query.npz")) and os.path.isfile(os.path.join(fx["B"], "extract_db.npz"))


def test_encode_equals_the_refits_own_extraction(fx, tr):
    out, ck, epoch = N.encode_endpoint(tr, fx["ep_b"], fx["cache"], "cpu", fx["meta"])
    assert ck == fx["ep_b"]["checkpoint_sha256"] and epoch == 0
    for s, nm in (("q", "query"), ("g", "db")):
        b = np.load(os.path.join(fx["B"], f"extract_{nm}.npz"))
        assert np.array_equal(out[s]["codes"].astype(np.int64), b["base_indices"])
        assert np.array_equal(out[s]["labels"].astype(np.int64), b["multi_hot_labels"])
        assert [str(p) for p in out[s]["paths"]] == [str(p) for p in b["image_paths"]]
        assert out[s]["codes"].shape == ((30, 15) if s == "q" else (120, 15))


def _copy_ep(fx, tmp_path):
    ep = dict(fx["ep"]); ck = tmp_path / "epoch_000.pth"; shutil.copy(fx["ep"]["checkpoint"], ck)
    rec = json.load(open(fx["ep"]["record"])); rec["checkpoint"]["path"] = str(ck)
    rp = tmp_path / "endpoint.json"; json.dump(rec, open(rp, "w"))
    ep.update(checkpoint=str(ck), record=str(rp), record_sha256=N.sha(str(rp)))
    return ep


def test_refuses_changed_checkpoint(fx, tr, tmp_path):
    ep = _copy_ep(fx, tmp_path); open(ep["checkpoint"], "ab").write(b"\0")
    with pytest.raises(N.GateError, match="E1 .*checkpoint bytes"):
        N.encode_endpoint(tr, ep, fx["cache"], "cpu", fx["meta"])


def test_refuses_changed_record(fx, tr, tmp_path):
    ep = _copy_ep(fx, tmp_path); open(ep["record"], "a").write(" ")
    with pytest.raises(N.GateError, match="E1 .*endpoint record"):
        N.encode_endpoint(tr, ep, fx["cache"], "cpu", fx["meta"])


def test_refuses_record_config_mismatch(fx, tr, tmp_path):
    ep = _copy_ep(fx, tmp_path); rec = json.load(open(ep["record"])); rec["effective_args"]["lr"] = 0.5
    json.dump(rec, open(ep["record"], "w")); ep["record_sha256"] = N.sha(ep["record"])
    with pytest.raises(N.GateError, match="E1 .*config"):
        N.encode_endpoint(tr, ep, fx["cache"], "cpu", fx["meta"])


def test_refuses_wrong_row_count(fx, tr):
    with pytest.raises(N.GateError, match="E2"):
        N.encode_endpoint(tr, fx["ep"], fx["cache"], "cpu", {"n_query": 31, "n_database": 120})


def test_main_writes_and_refuses(fx, tmp_path):
    man = tmp_path / "man.json"; man.write_text(json.dumps({"endpoints": {DS: [fx["ep"]]}}))
    out = tmp_path / "codes"
    assert N.main(["--manifest", str(man), "--man-sha", N.sha(str(man)), "--dataset", DS, "--features", fx["cache"], "--out_dir", str(out)]) == 0
    d = out / "bee2018_flickr25k_s43"
    assert sorted(os.listdir(d)) == ["encode_report.json", "extract_db.npz", "extract_query.npz", "raw.npz"]
    r = json.load(open(d / "encode_report.json")); assert r["files"]["raw.npz"] == N.sha(str(d / "raw.npz"))
    with pytest.raises(SystemExit, match="exists"):
        N.main(["--manifest", str(man), "--man-sha", N.sha(str(man)), "--dataset", DS, "--features", fx["cache"], "--out_dir", str(out)])
    with pytest.raises(SystemExit, match="manifest sha"):
        N.main(["--manifest", str(man), "--man-sha", "0" * 64, "--dataset", DS, "--features", fx["cache"], "--out_dir", str(tmp_path / "o2")])
    bad = dict(fx["ep"], checkpoint_sha256="0" * 64); man2 = tmp_path / "man2.json"; man2.write_text(json.dumps({"endpoints": {DS: [bad]}}))
    assert N.main(["--manifest", str(man2), "--man-sha", N.sha(str(man2)), "--dataset", DS, "--features", fx["cache"],
                   "--out_dir", str(tmp_path / "o3")]) == 2
    assert not (tmp_path / "o3").exists()


def test_refuses_record_checkpoint_sha(fx, tr, tmp_path):
    ep = _copy_ep(fx, tmp_path); rec = json.load(open(ep["record"])); rec["checkpoint"]["sha256"] = "1" * 64
    json.dump(rec, open(ep["record"], "w")); ep["record_sha256"] = N.sha(ep["record"])
    with pytest.raises(N.GateError, match="E1 .*endpoint record"):
        N.encode_endpoint(tr, ep, fx["cache"], "cpu", fx["meta"])


def test_refuses_record_epoch(fx, tr, tmp_path):
    ep = _copy_ep(fx, tmp_path); rec = json.load(open(ep["record"])); rec["epoch"] = 1
    json.dump(rec, open(ep["record"], "w")); ep["record_sha256"] = N.sha(ep["record"])
    with pytest.raises(N.GateError, match="E1 .*epoch"):
        N.encode_endpoint(tr, ep, fx["cache"], "cpu", fx["meta"])


def test_refuses_identity(fx, tr):
    ep = dict(fx["ep"], seed=44)
    with pytest.raises(N.GateError, match="E1 .*method / dataset / seed"):
        N.encode_endpoint(tr, ep, fx["cache"], "cpu", fx["meta"])


def test_refuses_feature_dim(fx, tr, tmp_path):
    c = tmp_path / "cache511"; c.mkdir()
    shutil.copy(os.path.join(fx["cache"], "image_ids.json"), c / "image_ids.json"); shutil.copy(os.path.join(fx["cache"], "meta.json"), c / "meta.json")
    np.save(c / "visual_global.f16.npy", np.load(os.path.join(fx["cache"], "visual_global.f16.npy"))[:, :511])
    with pytest.raises(N.GateError, match="E2 feature dim"):
        N.encode_endpoint(tr, fx["ep"], str(c), "cpu", fx["meta"])


@pytest.mark.parametrize("a", [np.full((2, 15), 4), np.zeros((2, 14), int), np.zeros((3, 15), int), np.zeros((2, 15), float), np.full((2, 15), -1)])
def test_check_codes_refuses(a):
    with pytest.raises(N.GateError, match="E3"):
        N.check_codes("x", a, 2)
    assert N.check_codes("x", np.full((2, 15), 3), 2).dtype == np.int8


@pytest.mark.parametrize("what", ["deploy", "labels"])
def test_refuses_extraction_disagreement(fx, tr, monkeypatch, what):
    real = tr._extract_dataset

    def wrapped(model, d, args):
        raw, deploy, labels, rest = real(model, d, args)
        if what == "deploy":
            deploy = np.asarray(deploy).copy(); deploy[0, 0] = (deploy[0, 0] + 1) % 4
        else:
            labels = np.asarray(labels).copy(); labels[0, 0] = 1 - labels[0, 0]
        return raw, deploy, labels, rest
    monkeypatch.setattr(tr, "_extract_dataset", wrapped)
    with pytest.raises(N.GateError, match="E3 deployment" if what == "deploy" else "E3 loader labels"):
        N.encode_endpoint(tr, fx["ep"], fx["cache"], "cpu", fx["meta"])


@pytest.mark.parametrize("change", ["extra_key", "missing_key"])
def test_refuses_checkpoint_that_does_not_strict_load(fx, tr, tmp_path, change):
    import torch
    payload = torch.load(fx["ep"]["checkpoint"], map_location="cpu", weights_only=False)
    sd = dict(payload["model"])
    if change == "extra_key":
        sd["not_a_parameter"] = torch.zeros(1)
    else:
        sd.pop(sorted(sd)[0])
    payload["model"] = sd
    ck = tmp_path / "epoch_000.pth"; torch.save(payload, ck)
    rec = json.load(open(fx["ep"]["record"])); rec["checkpoint"] = {"path": str(ck), "sha256": N.sha(str(ck))}
    rp = tmp_path / "endpoint.json"; json.dump(rec, open(rp, "w"))
    ep = dict(fx["ep"], checkpoint=str(ck), checkpoint_sha256=N.sha(str(ck)), record=str(rp), record_sha256=N.sha(str(rp)))
    with pytest.raises(N.GateError, match="E1 .*strict-load"):
        N.encode_endpoint(tr, ep, fx["cache"], "cpu", fx["meta"])
