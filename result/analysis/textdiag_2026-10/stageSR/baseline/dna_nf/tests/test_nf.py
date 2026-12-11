"""Synthetic tests for the NF tools (no real extraction, no checkpoint forward, no real scoring)."""
import io
import json
import os

import numpy as np
import pytest

import nf_common as N
import nf_extract as X
import nf_score as S

C = N.C
PARAMS = C.PARAMS_ROOT
REAL_MAN = os.path.join(os.path.dirname(N.__file__), "manifest", "NF_MANIFEST_s42.json")
if not os.path.exists(REAL_MAN):   # a mutation copy has no manifest folder: use the real one (read-only)
    REAL_MAN = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline/dna_nf/manifest/NF_MANIFEST_s42.json"


# ---------------------------------------------------------------- pack / guards / config
def test_pack_known_mapping():
    bits = np.zeros((2, 30), np.uint8)
    bits[0, :8] = [0, 0, 0, 1, 1, 0, 1, 1]
    out = N.pack(bits)
    assert out.shape == (2, 15) and out.dtype == np.int8
    assert out[0, :4].tolist() == [0, 1, 2, 3] and out[1].tolist() == [0] * 15


@pytest.mark.parametrize("bad", [np.zeros((2, 29), np.uint8), np.full((2, 30), 2, np.uint8), np.zeros((30,), np.uint8)])
def test_pack_refuses(bad):
    with pytest.raises(C.SRBError):
        N.pack(bad)


def _ck(ds_leaf, leaf_kind="P0s1", fname="epoch_004.pth"):
    return os.path.join(PARAMS, f"u0_cibhash_{ds_leaf}_30b_seed42", "attempt_001", "260916",
                        f"cibhash_{ds_leaf}_30b_{leaf_kind}_seed42_pabc", fname)


def test_guard_checkpoint_accepts_and_refuses():
    assert N.guard_checkpoint(_ck("nuswide"), "nus")
    for path, ds in ((_ck("flickr25k"), "nus"), (_ck("nuswide"), "flickr"), (_ck("mscoco"), "nus"),
                     (_ck("nuswide", "P0refit"), "nus"), (_ck("nuswide", fname="model.pth"), "nus"),
                     ("/tmp/epoch_004.pth", "nus")):
        with pytest.raises(C.SRBError):
            N.guard_checkpoint(path, ds)


GOOD_CFG = {"method": "cibhash", "bit": 30, "seed": 42, "val_split_ratio": 0.1, "val_split_seed": 42, "max_epoch": 60}


def test_check_config_accepts_dataset_names():
    assert N.check_config({**GOOD_CFG, "dataset": "NUSWIDE"}, "cibhash", "nus")["dataset"] == "NUSWIDE"
    assert N.check_config({**GOOD_CFG, "dataset": "Flickr25k"}, "cibhash", "flickr")["dataset"] == "Flickr25k"


@pytest.mark.parametrize("change", [{"dataset": "MSCOCO"}, {"dataset": None}, {"bit": 36}, {"seed": 43},
                                    {"val_split_ratio": 0.0}, {"val_split_seed": 1}, {"method": "oh"}])
def test_check_config_refuses(change):
    cfg = {**GOOD_CFG, "dataset": "NUSWIDE", **change}
    with pytest.raises(C.SRBError):
        N.check_config(cfg, "cibhash", "nus")


def test_cache_rows_bound_and_errors():
    ids = [f"img/{i}.jpg" for i in range(N.N_CACHE["flickr"])]
    assert N.cache_rows_for_paths(["img/3.jpg", "img/4999.jpg"], ids, "flickr").tolist() == [3, 4999]
    with pytest.raises(C.SRBError):
        N.cache_rows_for_paths(["img/5200.jpg"], ids, "flickr")          # extra DB rows are never population rows
    with pytest.raises(C.SRBError):
        N.cache_rows_for_paths(["img/3.jpg", "img/3.jpg"], ids, "flickr")
    with pytest.raises(C.SRBError):
        N.cache_rows_for_paths(["img/none.jpg"], ids, "flickr")
    with pytest.raises(C.SRBError):
        N.cache_rows_for_paths(["img/3.jpg"], ids[:100], "flickr")


# ---------------------------------------------------------------- scorer on a synthetic world
def world(seed=0, n=48, nq=12):
    rng = np.random.default_rng(seed)
    lab = (rng.random((n, 6)) < 0.35).astype(np.int8)
    lab[lab.sum(1) == 0, 0] = 1
    paths = [f"img/{i:03d}.jpg" for i in range(n)]
    axes = {"object": {"M": lab[:, :3].astype(bool), "vocab": ["a", "b", "c"], "provisional": False},
            "scene": {"M": lab[:, 3:].astype(bool), "vocab": ["d", "e", "f"], "provisional": False},
            "_paths": paths, "_labels": lab}
    q, g = np.arange(nq), np.arange(nq, n)
    return axes, q, g


def popz(axes, q, g):
    return {"q_rows": q.copy(), "g_rows": g.copy(), "q_paths": np.asarray([axes["_paths"][i] for i in q]),
            "g_paths": np.asarray([axes["_paths"][i] for i in g]), "q_labels": axes["_labels"][q].copy(),
            "g_labels": axes["_labels"][g].copy()}


def dna(axes, q, g, seed=1):
    rng = np.random.default_rng(seed)
    z = popz(axes, q, g)
    code = rng.integers(0, 4, (len(axes["_paths"]), 15)).astype(np.int8)
    z["q_dna"], z["g_dna"] = code[q], code[g]
    return z


def bits(axes, q, g, seed=2, const=False):
    rng = np.random.default_rng(seed)
    z = popz(axes, q, g)
    b = np.zeros((len(axes["_paths"]), 30), np.uint8) if const else rng.integers(0, 2, (len(axes["_paths"]), 30)).astype(np.uint8)
    z["q_bits"], z["g_bits"] = b[q], b[g]
    return z


def stored_of(axes, z):
    dist = S.SM.hamming(z["q_dna"], z["g_dna"])
    return S.label_map(dist, z["q_labels"], z["g_labels"])["legacy_mAP_at_R"]


def run(axes, ours_z, base, stored_delta=0.0, size=None, cross=True):
    ours = {n: (z, stored_of(axes, z) + stored_delta) for n, z in ours_z.items()}
    return S.score_dataset("nus", axes, ours, base, root="/nonexistent_root", cross=cross, expected_size=size)


def test_score_positive_and_cross_implementation_agree():
    axes, q, g = world()
    res, probs = run(axes, {"CUR": dna(axes, q, g)}, {"b1_estar": bits(axes, q, g), "b2_estar": bits(axes, q, g, seed=5)},
                     size=(12, 36))
    assert probs == [], probs
    for mode in ("bits", "pack", "packbio"):
        lab = res["b1_estar"][mode]["label"]
        assert abs(lab["legacy_mAP_at_R"] - lab["independent_legacy_mAP_at_R"]) <= 1e-12
    r = S.ranks(res, {"CUR": None}, "legacy_mAP_at_R")
    assert [x["rank"] for x in r] == [1, 2, 3] and {x["row"] for x in r} == {"CUR", "b1_estar", "b2_estar"}


def test_G1_stored_mismatch():
    axes, q, g = world()
    _, probs = run(axes, {"CUR": dna(axes, q, g)}, {"b1": bits(axes, q, g)}, stored_delta=1e-6)
    assert any(p.startswith("G1") for p in probs)


def test_G3_population_order():
    axes, q, g = world()
    b = bits(axes, q, g)
    perm = np.arange(len(g))[::-1]
    for k in ("g_rows", "g_paths", "g_labels", "g_bits"):
        b[k] = b[k][perm]
    _, probs = run(axes, {"CUR": dna(axes, q, g)}, {"b1": b})
    assert any(p.startswith("G3") for p in probs)


def test_G4_gallery_labels():
    axes, q, g = world()
    b = bits(axes, q, g)
    b["g_labels"] = b["g_labels"].copy()
    b["g_labels"][0] = 1 - b["g_labels"][0]
    _, probs = run(axes, {"CUR": dna(axes, q, g)}, {"b1": b})
    assert any(p.startswith("G4") and "g_labels" in p for p in probs)


def test_G4_query_labels():
    axes, q, g = world()
    o = dna(axes, q, g)
    o["q_labels"] = o["q_labels"].copy()
    o["q_labels"][0] = 1 - o["q_labels"][0]
    _, probs = run(axes, {"CUR": o}, {"b1": bits(axes, q, g)})
    assert any(p.startswith("G4") and "q_labels" in p for p in probs)


def test_G6_pack_equal_bits():
    axes, q, g = world()
    _, probs = run(axes, {"CUR": dna(axes, q, g)}, {"b1": bits(axes, q, g, const=True)}, cross=False)
    assert any(p.startswith("G6") for p in probs)


def test_G7_independent_mismatch(monkeypatch):
    axes, q, g = world()
    monkeypatch.setattr(S, "cross_dna", lambda *a: -1.0)
    _, probs = run(axes, {"CUR": dna(axes, q, g)}, {"b1": bits(axes, q, g)})
    assert any(p.startswith("G7 CUR") for p in probs) and any(p.startswith("G7 b1/pack") for p in probs)


def test_G7_independent_bits_mismatch(monkeypatch):
    axes, q, g = world()
    monkeypatch.setattr(S, "cross_bits", lambda *a: -1.0)
    _, probs = run(axes, {"CUR": dna(axes, q, g)}, {"b1": bits(axes, q, g)})
    assert any(p.startswith("G7 b1/bits") for p in probs)


def test_G8_size():
    axes, q, g = world()
    _, probs = run(axes, {"CUR": dna(axes, q, g)}, {"b1": bits(axes, q, g)}, size=(1050, 9450))
    assert any(p.startswith("G8") for p in probs)


def test_G5_packbio_invalid(monkeypatch):
    axes, q, g = world()
    import dna_utils.bio_constraints as B
    real = B.batch_project_to_valid

    def broken(codes, **kw):
        r = real(codes, **kw)
        r["projected_codes"] = np.zeros_like(r["projected_codes"])      # AAAA... violates GC and run limits
        return r
    monkeypatch.setattr(B, "batch_project_to_valid", broken)
    _, probs = run(axes, {"CUR": dna(axes, q, g)}, {"b1": bits(axes, q, g)}, cross=False)
    assert any(p.startswith("G5") for p in probs)


def test_import_from_refuses_shadow(tmp_path):
    with pytest.raises(C.SRBError):
        S.import_from("json", str(tmp_path), "json.py")


# ---------------------------------------------------------------- extraction plumbing with fakes
class FakeModel:
    def eval(self):
        return self

    def __call__(self, x):
        import torch
        w = torch.linspace(-1, 1, 512 * 30).reshape(512, 30)
        return {"continuous_code": x @ w}


@pytest.fixture(scope="module")
def real_man():
    return json.load(open(REAL_MAN))


def fake_man(real_man, tmp_path, ds="nus"):
    """Real manifest entries, except the features file (a fake array with its own sha)."""
    man = json.loads(json.dumps(real_man))
    feat = np.random.default_rng(0).standard_normal((N.N_CACHE[ds], 512)).astype(np.float16)
    p = tmp_path / f"feat_{ds}.npy"
    np.save(p, feat)
    man["datasets"][ds]["substitute_features"]["path"] = str(p)
    man["datasets"][ds]["substitute_features"]["sha256"] = C.sha(str(p))
    return man


def loader_with(cfg):
    return lambda raw: {"config": cfg}


def test_extract_with_fakes(real_man, tmp_path):
    man = fake_man(real_man, tmp_path)
    out = str(tmp_path / "cibhash_estar.npz")
    side = X.extract(man, "nus", "cibhash", "estar", out, builder=lambda p: FakeModel(),
                     loader=loader_with({**GOOD_CFG, "dataset": "NUSWIDE"}))
    z = np.load(out)
    assert z["q_bits"].shape == (1050, 30) and z["g_bits"].shape == (9450, 30)
    assert side["checkpoint_sha256"] == man["datasets"]["nus"]["methods"]["cibhash"]["estar"]["sha256"]
    assert int(z["g_cache_rows"].max()) < 10500
    with pytest.raises(C.SRBError):                       # refuses an existing output
        X.extract(man, "nus", "cibhash", "estar", out, builder=lambda p: FakeModel(),
                  loader=loader_with({**GOOD_CFG, "dataset": "NUSWIDE"}))


def test_extract_refuses_checkpoint_sha(real_man, tmp_path):
    man = fake_man(real_man, tmp_path)
    man["datasets"]["nus"]["methods"]["cibhash"]["estar"]["sha256"] = "0" * 64
    with pytest.raises(C.SRBError):
        X.extract(man, "nus", "cibhash", "estar", str(tmp_path / "x.npz"), builder=lambda p: FakeModel(),
                  loader=loader_with({**GOOD_CFG, "dataset": "NUSWIDE"}))


def test_extract_refuses_config_dataset(real_man, tmp_path):
    man = fake_man(real_man, tmp_path)
    with pytest.raises(C.SRBError):
        X.extract(man, "nus", "cibhash", "estar", str(tmp_path / "x.npz"), builder=lambda p: FakeModel(),
                  loader=loader_with({**GOOD_CFG, "dataset": "MSCOCO"}))


def test_extract_refuses_features_sha(real_man, tmp_path):
    man = fake_man(real_man, tmp_path)
    man["datasets"]["nus"]["substitute_features"]["sha256"] = "1" * 64
    with pytest.raises(C.SRBError):
        X.extract(man, "nus", "cibhash", "estar", str(tmp_path / "x.npz"), builder=lambda p: FakeModel(),
                  loader=loader_with({**GOOD_CFG, "dataset": "NUSWIDE"}))


def test_extract_roles(real_man, tmp_path):
    man = fake_man(real_man, tmp_path)
    with pytest.raises(C.SRBError):
        X.entry_for(man, "coco", "oh", "estar")            # coco only for the control rows
    with pytest.raises(C.SRBError):
        X.entry_for(man, "cifar", "cibhash", "estar")      # unknown dataset
    with pytest.raises(C.SRBError):
        X.entry_for(man, "nus", "crovca", "final")         # NA entry
    with pytest.raises(C.SRBError):
        X.entry_for(man, "nus", "greedyhash", "final")     # same_as_estar entry is never extracted
    e, sub, tmpl = X.entry_for(man, "coco", "cibhash", "final")
    assert e["sha256"] == man["control"]["rows"]["cibhash_final"]["sha256"]


def test_control_compare(tmp_path):
    a = {"q_z": np.ones((2, 30), np.float32), "g_z": np.zeros((3, 30), np.float32)}
    for k in ("q_bits", "g_bits", "q_bits_gt0", "g_bits_gt0"):
        a[k] = np.zeros((2 if k.startswith("q") else 3, 30), np.uint8)
    for k in ("q_rows", "g_rows", "q_cache_rows", "g_cache_rows"):
        a[k] = np.arange(2 if k.startswith("q") else 3)
    a["q_labels"], a["g_labels"] = np.zeros((2, 4), np.int8), np.zeros((3, 4), np.int8)
    a["q_paths"], a["g_paths"] = np.asarray(["x", "y"]), np.asarray(["u", "v", "w"])
    ref = tmp_path / "ref.npz"
    np.savez(ref, **a)
    man = {"control": {"rows": {"r": {"expected_npz": str(ref), "expected_npz_sha256": C.sha(str(ref))}}}}
    got = tmp_path / "got.npz"
    np.savez(got, **a)
    assert X.control_compare(str(got), man, "r")["pass"]
    b = dict(a)
    b["g_z"] = b["g_z"].copy()
    b["g_z"][0, 0] = np.float32(1e-7)
    got2 = tmp_path / "got2.npz"
    np.savez(got2, **b)
    r = X.control_compare(str(got2), man, "r")
    assert not r["pass"] and r["arrays_equal"]["g_z"] is False


# ---------------------------------------------------------------- state digest (no checkpoint state change)
class MutatingModel:
    def __init__(self):
        import torch
        self.w = torch.nn.Parameter(torch.linspace(-1, 1, 512 * 30).reshape(512, 30))

    def eval(self):
        return self

    def state_dict(self):
        return {"w": self.w}

    def __call__(self, x):
        import torch
        with torch.no_grad():
            self.w.add_(1e-3)                                  # changes the state during the forward
        return {"continuous_code": x @ self.w}


def test_state_digest_change_refused(real_man, tmp_path):
    man = fake_man(real_man, tmp_path)
    with pytest.raises(C.SRBError, match="state"):
        X.extract(man, "nus", "cibhash", "estar", str(tmp_path / "m.npz"), builder=lambda p: MutatingModel(),
                  loader=loader_with({**GOOD_CFG, "dataset": "NUSWIDE"}))


def test_state_digest_recorded(real_man, tmp_path):
    man = fake_man(real_man, tmp_path)
    side = X.extract(man, "nus", "cibhash", "estar", str(tmp_path / "s.npz"), builder=lambda p: FakeModel(),
                     loader=loader_with({**GOOD_CFG, "dataset": "NUSWIDE"}))
    assert side["state_digest"]["equal"] is True and side["device"] == "cpu"


# ---------------------------------------------------------------- collect_inputs: G2 identities + G9 exact row set
def synth_inputs(tmp_path, extra_final=False, digest_equal=True, ckpt_sha="c" * 64, listed=1):
    axes, q, g = world()
    od = tmp_path / "ours.npz"
    np.savez(od, **dna(axes, q, g))
    xdir = tmp_path / "x" / "nus"
    xdir.mkdir(parents=True)
    names = ["b_estar"] + (["b_final"] if extra_final else [])
    for n in names:
        p = xdir / f"{n}.npz"
        np.savez(p, **bits(axes, q, g))
        side = {"dataset": "nus", "method": "b", "role": n.split("_")[1], "epoch": 4, "checkpoint_sha256": "c" * 64,
                "features_sha256": "f" * 64, "template_sha256": "t" * 64, "npz_sha256": C.sha(str(p)),
                "state_digest": {"equal": digest_equal}}
        (xdir / f"{n}.json").write_text(json.dumps(side))
    man = {"datasets": {"nus": {"ours": {"CUR": {"path": str(od), "sha256": C.sha(str(od)), "stored_legacy_mAP_at_R": 0.5}},
                                "methods": {"b": {"estar": {"status": "listed", "epoch": 4, "sha256": ckpt_sha},
                                                  "final": {"status": "same_as_estar", "epoch": 4}}},
                                "substitute_features": {"sha256": "f" * 64}, "template": {"sha256": "t" * 64},
                                "expected_counts": {"listed": listed}}}}
    return man, str(tmp_path / "x")


def test_collect_inputs_positive(tmp_path):
    man, xd = synth_inputs(tmp_path)
    control, ours, base, inputs, probs = S.collect_inputs(man, "nus", xd)
    assert probs == [] and not control and list(base) == ["b_estar"] and list(ours) == ["CUR"]


def test_G9_extra_file(tmp_path):
    man, xd = synth_inputs(tmp_path, extra_final=True)
    probs = S.collect_inputs(man, "nus", xd)[4]
    assert any(p.startswith("G9 extraction files") for p in probs)


def test_G9_expected_count(tmp_path):
    man, xd = synth_inputs(tmp_path, listed=2)
    probs = S.collect_inputs(man, "nus", xd)[4]
    assert any(p.startswith("G9 listed rows") for p in probs)


def test_G2_sidecar_checkpoint(tmp_path):
    man, xd = synth_inputs(tmp_path, ckpt_sha="d" * 64)
    probs = S.collect_inputs(man, "nus", xd)[4]
    assert any(p.startswith("G2 b_estar: sidecar checkpoint_sha256") for p in probs)


def test_G2_state_digest_flag(tmp_path):
    man, xd = synth_inputs(tmp_path, digest_equal=False)
    probs = S.collect_inputs(man, "nus", xd)[4]
    assert any("state digest" in p for p in probs)


def test_G2_own_sha(tmp_path):
    man, xd = synth_inputs(tmp_path)
    man["datasets"]["nus"]["ours"]["CUR"]["sha256"] = "0" * 64
    with pytest.raises(C.SRBError):
        S.collect_inputs(man, "nus", xd)


# ---------------------------------------------------------------- GC: control values must reproduce exactly
def control_world(tmp_path):
    code = {"A": {"O": {"ap": 0.5, "ap_n": 10, "p10": 0.4, "p100": 0.3}}, "graded": {"ndcg10": .1, "ndcg100": .2, "ndcg1000": .3},
            "label": {"legacy_mAP_at_R": .6, "tie_mAP_at_R": .4, "tie_n_query": 10}, "gallery_unique_code_ratio": .7}
    row = {m: json.loads(json.dumps(code)) for m in ("bits", "pack", "packbio")}
    row["projection"] = {"q_valid_before": .6, "g_valid_before": .6, "q_mean_edits": .5, "g_mean_edits": .5}
    dna_m = {"CURRENT_s42": json.loads(json.dumps(code)), "cibhash_estar": row}
    srb_m = {"cibhash_estar": {"A": {"O": {"ap": 0.5}}}}
    pd, ps = tmp_path / "dna.json", tmp_path / "srb.json"
    pd.write_text(json.dumps({"models": dna_m}))
    ps.write_text(json.dumps({"models": srb_m}))
    man = {"control": {"ours": {"CURRENT_s42": {}}, "rows": {"cibhash_estar": {}},
                       "expected_values": {"srb_dna": {"path": str(pd), "sha256": C.sha(str(pd))},
                                           "srb_bits": {"path": str(ps), "sha256": C.sha(str(ps))}}}}
    res = json.loads(json.dumps(dna_m))
    return man, res


def test_GC_reproduces(tmp_path):
    man, res = control_world(tmp_path)
    assert S.control_value_problems(res, man) == []


@pytest.mark.parametrize("path", [("CURRENT_s42", "label", "legacy_mAP_at_R"), ("cibhash_estar", "packbio", "A"),
                                  ("cibhash_estar", "projection", "q_mean_edits")])
def test_GC_detects_difference(tmp_path, path):
    man, res = control_world(tmp_path)
    if path[1] == "label":
        res[path[0]]["label"][path[2]] += 1e-12
    elif path[1] == "packbio":
        res[path[0]]["packbio"]["A"]["O"]["ap"] = 0.5000001
    else:
        res[path[0]]["projection"][path[2]] = 0.51
    assert any(p.startswith("GC") for p in S.control_value_problems(res, man))


def test_GC_missing_row(tmp_path):
    man, res = control_world(tmp_path)
    del res["cibhash_estar"]
    assert any("not scored" in p for p in S.control_value_problems(res, man))


def test_extract_refuses_rows_file_sha(real_man, tmp_path):
    man = fake_man(real_man, tmp_path)
    man["datasets"]["nus"]["substitute_features"]["opt_train_rows_file_sha256"] = "2" * 64
    with pytest.raises(C.SRBError):
        X.extract(man, "nus", "cibhash", "estar", str(tmp_path / "x.npz"), builder=lambda p: FakeModel(),
                  loader=loader_with({**GOOD_CFG, "dataset": "NUSWIDE"}))


def test_table_refuses_failed_control(tmp_path):
    import nf_table as T
    sd = tmp_path / "score"
    sd.mkdir()
    (sd / "NF_CONTROL_coco.json").write_text(json.dumps({"pass": False, "controls_problems": ["GC x"], "control": True,
                                                         "models": {}}))
    assert T.main(["--score_dir", str(sd), "--out", str(tmp_path / "t.md")]) == 4 and not (tmp_path / "t.md").exists()
