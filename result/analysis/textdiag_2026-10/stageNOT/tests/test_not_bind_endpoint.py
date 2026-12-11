"""(2026-12-03, NOT package) Tests of not_bind_endpoint.py on a SYNTHETIC fixture (random features, own lists; no real data, no real list).
One real refit: the gdna_native_off_dev trainer with the driver's refit argv (not_argv.refit_argv with the fixture cache / dataset root
patched in) + --stop_before_test, bee2018, E* = 0, CPU, under not_run_traced.py. Every refusal test changes ONE thing in a copy.
Run:  PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider --basetemp <scratch> tests/test_not_bind_endpoint.py
"""
import copy
import json
import os
import shutil
import subprocess
import sys
from argparse import Namespace

import numpy as np
import pytest
import torch

NOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, NOT)
import not_argv  # noqa: E402
import not_bind_endpoint as B  # noqa: E402

PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
OFF = "/home/yschoi/gdna_native_off_dev"


def _fixture(root):
    rng = np.random.default_rng(20261203)
    ds = os.path.join(root, "dsroot", "Flickr25k", "setting1"); os.makedirs(ds)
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
    json.dump({"N": len(ids), "D_proj": 512, "dtype": "float16", "fixture": "synthetic"}, open(os.path.join(cache, "meta.json"), "w"))
    return os.path.join(root, "dsroot"), cache


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("bind"))
    dsroot, cache = _fixture(root)
    saved = (dict(not_argv.CACHE), not_argv.DS_ROOT)
    not_argv.CACHE["Flickr25k"] = cache; not_argv.DS_ROOT = dsroot
    refit = os.path.join(root, "refit")
    argv = not_argv.refit_argv("bee2018", "Flickr25k", 43, 0, refit)
    trace = os.path.join(root, "trace.json")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", GDNA_NATIVE_DNA_BASES="15", OMP_NUM_THREADS="8")
    env.pop("PYTHONPATH", None)
    p = subprocess.run([PY, "-B", os.path.join(NOT, "not_run_traced.py"), trace] + [str(x) for x in argv[1:]], cwd=OFF, env=env,
                       capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-2000:]
    stage1 = os.path.join(root, "stage1_record.json")
    json.dump({"method": "bee2018", "dataset": "Flickr25k", "seed": 43, "selection_kind": "estar_sealed_verify_selection",
               "is_estar": True, "smoke_horizon": None,
               "audit": {"best_epoch_zero_based": 0, "best_val_raw_mAP_at_R": 0.5,
                         "selected_stage1_checkpoint": {"path": "/fixture/epoch_000.pth", "sha256": "0" * 64}}}, open(stage1, "w"))
    yield {"root": root, "refit": refit, "trace": trace, "stage1": stage1}
    not_argv.CACHE.clear(); not_argv.CACHE.update(saved[0]); not_argv.DS_ROOT = saved[1]


def _ns(b, **kw):
    a = dict(method="bee2018", dataset="Flickr25k", seed=43, refit_dir=b["refit"], stage1_record=b["stage1"],
             refit_trace=b["trace"], smoke="-", out="/nonexistent/never_written.json")
    a.update(kw)
    return Namespace(**a)


def _copy(b, tmp_path):
    d = dict(b)
    d["refit"] = str(tmp_path / "refit"); shutil.copytree(b["refit"], d["refit"])
    for k in ("trace", "stage1"):
        d[k] = str(tmp_path / os.path.basename(b[k])); shutil.copy(b[k], d[k])
    # the trace argv / config 'out' name the original refit dir: rewrite both to the copy so only the tested change differs
    t = json.load(open(d["trace"])); t["argv"] = [d["refit"] if x == b["refit"] else x for x in t["argv"]]
    json.dump(t, open(d["trace"], "w"))
    c = json.load(open(os.path.join(d["refit"], "config.json"))); c["out"] = d["refit"]
    json.dump(c, open(os.path.join(d["refit"], "config.json"), "w"))
    ck = os.path.join(d["refit"], "epoch_000.pth")
    pl = torch.load(ck, map_location="cpu", weights_only=False); pl["config"]["out"] = d["refit"]; torch.save(pl, ck)
    return d


def _edit_json(path, fn):
    x = json.load(open(path)); fn(x); json.dump(x, open(path, "w"))


def test_positive_binds(built):
    rec = B.bind(_ns(built))
    assert rec["epoch"] == 0 and rec["refit_epochs"] == 1 and rec["seed"] == 43 and rec["run_tag"] == "bee2018_flickr25k_s43"
    assert rec["checkpoint"]["sha256"] == B.sha(os.path.join(built["refit"], "epoch_000.pth"))
    assert rec["effective_args"]["stop_before_test"] is True and rec["is_smoke"] is False
    assert rec["source_identity"]["trainer_sha256"] == B.sha(B.TRAINER)
    t = json.load(open(built["trace"]))
    assert t["official_opens"] == [] and t["data_opens"] == []       # the fixture's own setting1/test.txt / database.txt were never opened
    assert sorted(os.listdir(built["refit"])) == ["config.json", "epoch_000.pth", "log.csv"]


def test_positive_copy_binds(built, tmp_path):
    assert B.bind(_ns(_copy(built, tmp_path)))["epoch"] == 0      # the copy helper alone changes nothing a gate sees


@pytest.mark.parametrize("change,msg", [
    (lambda r: r.update(seed=44), "B1"),
    (lambda r: r.update(selection_kind="smoke_short_grid_not_estar", is_estar=False, smoke_horizon=10), "B1"),
    (lambda r: r.update(is_estar=False), "B1"),
    (lambda r: r.update(smoke_horizon=10), "B1"),
    (lambda r: r["audit"].update(best_epoch_zero_based=1), "B2"),
])
def test_stage1_record_refusals(built, tmp_path, change, msg):
    d = _copy(built, tmp_path); _edit_json(d["stage1"], change)
    with pytest.raises(B.BindError, match=msg):
        B.bind(_ns(d))


def test_smoke_record_needs_smoke_flag(built, tmp_path):
    d = _copy(built, tmp_path)
    with pytest.raises(B.BindError, match="B1"):
        B.bind(_ns(d, smoke="10"))
    _edit_json(d["stage1"], lambda r: r.update(selection_kind="smoke_short_grid_not_estar", is_estar=False, smoke_horizon=10))
    assert B.bind(_ns(d, smoke="10"))["is_smoke"] is True
    with pytest.raises(B.BindError, match="B1"):
        B.bind(_ns(d, smoke="15"))


@pytest.mark.parametrize("key,val", [("epochs", 2), ("seed", 44), ("val_split_ratio", 0.1), ("save_soft_probs", False),
                                     ("steps_per_epoch", 999), ("out", "/elsewhere")])
def test_config_refusals(built, tmp_path, key, val):
    d = _copy(built, tmp_path); _edit_json(os.path.join(d["refit"], "config.json"), lambda c: c.update({key: val}))
    with pytest.raises(B.BindError, match="B2"):
        B.bind(_ns(d))


def test_missing_stop_flag_refused(built, tmp_path):
    d = _copy(built, tmp_path); _edit_json(os.path.join(d["refit"], "config.json"), lambda c: c.pop("stop_before_test"))
    with pytest.raises(B.BindError, match="B2 refit config lacks stop_before_test"):
        B.bind(_ns(d))


@pytest.mark.parametrize("extra", ["epoch_001.pth", "evaluation_native_dna.json", "extract_query.npz", "selection.json",
                                   "val_split.json", "eval_val_epoch_000.json"])
def test_refit_dir_extra_file_refused(built, tmp_path, extra):
    d = _copy(built, tmp_path); open(os.path.join(d["refit"], extra), "w").close()
    with pytest.raises(B.BindError, match="B3"):
        B.bind(_ns(d))


def test_missing_checkpoint_refused(built, tmp_path):
    d = _copy(built, tmp_path); os.remove(os.path.join(d["refit"], "epoch_000.pth"))
    with pytest.raises(B.BindError, match="B3"):
        B.bind(_ns(d))


def test_log_rows_refused(built, tmp_path):
    d = _copy(built, tmp_path); p = os.path.join(d["refit"], "log.csv")
    lines = open(p).read().splitlines(); open(p, "w").write("\n".join(lines[:1]) + "\n")
    with pytest.raises(B.BindError, match="B3 log.csv epochs"):
        B.bind(_ns(d))


def test_checkpoint_epoch_refused(built, tmp_path):
    d = _copy(built, tmp_path); ck = os.path.join(d["refit"], "epoch_000.pth")
    pl = torch.load(ck, map_location="cpu", weights_only=False); pl["epoch"] = 1; torch.save(pl, ck)
    with pytest.raises(B.BindError, match="B4 checkpoint epoch"):
        B.bind(_ns(d))


def test_checkpoint_config_refused(built, tmp_path):
    d = _copy(built, tmp_path); ck = os.path.join(d["refit"], "epoch_000.pth")
    pl = torch.load(ck, map_location="cpu", weights_only=False); pl["config"]["lr"] = 0.5; torch.save(pl, ck)
    with pytest.raises(B.BindError, match="B4 checkpoint config"):
        B.bind(_ns(d))


def test_checkpoint_weights_shape_refused(built, tmp_path):
    d = _copy(built, tmp_path); ck = os.path.join(d["refit"], "epoch_000.pth")
    pl = torch.load(ck, map_location="cpu", weights_only=False); k = next(iter(pl["model"])); pl["model"].pop(k); torch.save(pl, ck)
    with pytest.raises(B.BindError, match="B4 checkpoint does not strict-load"):
        B.bind(_ns(d))


@pytest.mark.parametrize("change", [
    lambda t: t.update(exit=1),
    lambda t: t.update(official_opens=["/x/Flickr25k/setting1/test.txt"]),
    lambda t: t.update(data_opens=["/data/x"]),
    lambda t: t.pop("official_opens"),
    lambda t: t.update(script="/home/yschoi/gdna_native_dev/scripts/train_native_dna_baseline.py"),
    lambda t: t["argv"].pop(),                                     # --stop_before_test missing from the traced argv
    lambda t: t["argv"].__setitem__(t["argv"].index("--seed") + 1, "44"),
])
def test_trace_refusals(built, tmp_path, change):
    d = _copy(built, tmp_path); _edit_json(d["trace"], change)
    with pytest.raises(B.BindError, match="B5"):
        B.bind(_ns(d))


def test_main_refuses_existing_out_and_writes_once(built, tmp_path):
    out = tmp_path / "ep.json"
    saved = sys.argv
    try:
        sys.argv = ["x", "--method", "bee2018", "--dataset", "Flickr25k", "--seed", "43", "--refit-dir", built["refit"], "--stage1-record",
                    built["stage1"], "--refit-trace", built["trace"], "--smoke", "-", "--out", str(out)]
        assert B.main() == 0 and json.load(open(out))["epoch"] == 0
        before = open(out, "rb").read()
        assert B.main() == 2 and open(out, "rb").read() == before
        sys.argv[sys.argv.index("--seed") + 1] = "44"; out2 = tmp_path / "ep2.json"; sys.argv[-1] = str(out2)
        assert B.main() == 2 and not out2.exists()
    finally:
        sys.argv = saved
