"""SRB-s42 synthetic / fake checks (no real checkpoint, no real feature array, no real code file is read).
Reads only the real train-split annotation list (setting1/train.txt) and the official path lists for the exclusion check,
as the SR tests do."""
import hashlib
import json
import os

import numpy as np
import pytest
import torch

import srb_anchor as AN
import srb_common as C
import srb_extract as EX
import srb_manifest as MF
import srb_regress as RG
import srb_score as S
import sr_axes as AX
import sr_data as D
import sr_metrics as SM
import sr_score as SC

RNG = np.random.default_rng(7)


# ----------------------------------------------------------------------------------------------- synthetic SR world
def synth_world(nq=12, ng=40, seed=0):
    """Synthetic COCO-like axes (O, O-p, A, L) and a population; paths are train.txt-relative strings."""
    r = np.random.default_rng(seed)
    n = nq + ng
    paths = [f"images/train2014/COCO_train2014_{i:012d}.jpg" for i in range(n)]
    lab = (r.random((n, 80)) < .05).astype(np.int8)
    lab[: n // 3, 0] = 1
    A = r.random((n, 6)) < .3
    A[::5] = False                      # unobserved rows -> judged mask / NA paths
    L = r.random((n, 4)) < .4
    axes = {"O": {"M": lab.astype(bool), "vocab": [f"c{i}" for i in range(80)], "provisional": False},
            "O-p": {"M": lab[:, 1:].astype(bool), "vocab": [f"c{i}" for i in range(1, 80)], "provisional": False},
            "A": {"M": A, "vocab": [f"a{i}" for i in range(6)], "provisional": False},
            "L": {"M": L, "vocab": [f"l{i}" for i in range(4)], "provisional": False},
            "_paths": paths, "_labels": lab}
    q = np.arange(nq)
    g = np.arange(nq, n)
    return axes, q, g


def pop(axes, q, g):
    return {"q_rows": q.astype(np.int64), "g_rows": g.astype(np.int64),
            "q_paths": np.asarray([axes["_paths"][i] for i in q]), "g_paths": np.asarray([axes["_paths"][i] for i in g]),
            "q_labels": axes["_labels"][q], "g_labels": axes["_labels"][g]}


def dna_npz(axes, q, g, seed=1):
    r = np.random.default_rng(seed)
    z = pop(axes, q, g)
    z["q_dna"] = r.integers(0, 4, (len(q), 15)).astype(np.int8)
    z["g_dna"] = r.integers(0, 4, (len(g), 15)).astype(np.int8)
    z["q_slot"] = z["q_dna"].reshape(-1, 5, 3)
    z["g_slot"] = z["g_dna"].reshape(-1, 5, 3)
    return z


def bits_npz(axes, q, g, seed=2):
    r = np.random.default_rng(seed)
    z = pop(axes, q, g)
    z["q_bits"] = r.integers(0, 2, (len(q), 30)).astype(np.uint8)
    z["g_bits"] = r.integers(0, 2, (len(g), 30)).astype(np.uint8)
    return z


# ----------------------------------------------------------------------------------------------- bit rules / guards
def test_native_rule_maps_exact_zero_to_one_and_gt0_to_zero():
    z = np.array([[-1.0, 0.0, 2.0, -0.0]])
    assert C.native_bits(z).tolist() == [[0, 1, 1, 1]]
    assert C.gt0_bits(z).tolist() == [[0, 0, 1, 0]]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_bit_rules_refuse_non_finite(bad):
    with pytest.raises(C.SRBError):
        C.native_bits(np.array([[0.5, bad]]))
    with pytest.raises(C.SRBError):
        C.gt0_bits(np.array([[0.5, bad]]))


@pytest.mark.parametrize("p", ["/x/oh_mscoco_30b_P0refit_seed42_a_e169/epoch_169.pth", "/x/stageT/out/a.npz",
                               "/x/a_dnaeval/b.json", "/x/MSCOCO/setting1/test.txt", "/x/MSCOCO/setting1/database.txt",
                               "/x/stageTA/out/quarantine_unread/a", "/x/official_codes.npz"])
def test_guard_refuses_forbidden_paths(p):
    with pytest.raises(C.SRBError):
        C.guard_path(p, "x")


def test_guard_allows_pytest_temp_paths(tmp_path):
    assert C.guard_path(tmp_path / "test_case" / "a.npz", "x")


def test_guard_checkpoint_requires_p0s1_under_params(tmp_path, monkeypatch):
    root = tmp_path / "params"
    good = root / "u0_oh_mscoco_30b_seed42/attempt_001/260916/oh_mscoco_30b_P0s1_seed42_pX/epoch_199.pth"
    good.parent.mkdir(parents=True)
    good.write_bytes(b"x")
    monkeypatch.setattr(C, "PARAMS_ROOT", str(root))
    assert C.guard_checkpoint(good)
    for bad in (tmp_path / "elsewhere/oh_mscoco_30b_P0s1_seed42_pX/epoch_199.pth",
                root / "u0_oh_mscoco_30b_seed42/attempt_001/260916/oh_mscoco_36b_P0s1_seed42_pX/epoch_199.pth",
                root / "u0_oh_mscoco_30b_seed42/attempt_001/260916/oh_mscoco_30b_P0s1_seed43_pX/epoch_199.pth"):
        with pytest.raises(C.SRBError):
            C.guard_checkpoint(bad)


# ----------------------------------------------------------------------------------------------- scorer
def test_a_layer_on_dna_equals_sr_score_model_A_block():
    axes, q, g = synth_world()
    z = dna_npz(axes, q, g)
    ref, ref_perq = SC.score_model("coco", axes, z)
    res, perq = S.score_inputs("coco", axes, {"CUR": z})
    assert json.dumps(res["CUR"]["A"], sort_keys=True) == json.dumps(ref["A"], sort_keys=True)
    assert json.dumps(res["CUR"]["coverage"], sort_keys=True) == json.dumps(ref["coverage"], sort_keys=True)
    for k, v in ref_perq.items():
        if k.startswith("A/"):
            assert perq["CUR"][k] == v


def test_native_hamming_is_bit_mismatch_count_and_drives_ap():
    axes, q, g = synth_world()
    z = bits_npz(axes, q, g)
    brute = (z["q_bits"][:, None, :] != z["g_bits"][None, :, :]).sum(-1)
    assert np.array_equal(SM.hamming(z["q_bits"], z["g_bits"]), brute)
    res, perq = S.score_inputs("coco", axes, {"B": z})
    share, judged = AX.share_judged(axes["O"], q, g)
    want = [SM.tie_ap_at_r(brute[i], share[i], judged[i], R=SC.R_CUT)[0] for i in range(len(q))]
    assert perq["B"]["A/O/ap"] == want
    assert res["B"]["code_kind"] == "bits" and "bit Hamming" in res["B"]["distance"]


def test_all_tied_distances_give_tie_aware_chance_ap():
    axes, q, g = synth_world()
    z = bits_npz(axes, q, g)
    z["q_bits"][:] = 0
    z["g_bits"][:] = 0
    res, perq = S.score_inputs("coco", axes, {"B": z})
    for i, v in enumerate(perq["B"]["A/O/ap"]):
        if v is not None:
            share, judged = AX.share_judged(axes["O"], q, g)
            nj, nr = int(judged[i].sum()), int(share[i].sum())
            assert v == pytest.approx(SM.chance_ap_at_r(nj, nr, R=SC.R_CUT), abs=1e-12)


def test_na_and_support_counts_follow_the_judged_mask():
    axes, q, g = synth_world()
    z = bits_npz(axes, q, g)
    res, perq = S.score_inputs("coco", axes, {"B": z})
    share, judged = AX.share_judged(axes["A"], q, g)
    valid = [i for i in range(len(q)) if judged[i].sum() > 0 and share[i].sum() > 0]
    assert res["B"]["A"]["A"]["ap_n"] == len(valid)
    assert [i for i, v in enumerate(perq["B"]["A/A/ap"]) if v is not None] == valid
    assert res["B"]["coverage"]["A"]["queries_without_judged_gallery"] == int((judged.sum(1) == 0).sum())


@pytest.mark.parametrize("kind", ["permute_g", "duplicate_q", "drop_g", "permute_q"])
def test_population_errors_are_refused(kind):
    axes, q, g = synth_world()
    cur = dna_npz(axes, q, g)
    b = bits_npz(axes, q, g)
    if kind == "permute_g":
        perm = np.r_[1, 0, np.arange(2, len(g))]
        for k in ("g_rows", "g_paths", "g_labels", "g_bits"):
            b[k] = b[k][perm]
    elif kind == "permute_q":
        perm = np.r_[1, 0, np.arange(2, len(q))]
        for k in ("q_rows", "q_paths", "q_labels", "q_bits"):
            b[k] = b[k][perm]
    elif kind == "duplicate_q":
        b["q_rows"] = b["q_rows"].copy()
        b["q_rows"][1] = b["q_rows"][0]
        b["q_paths"] = b["q_paths"].copy()
        b["q_paths"][1] = b["q_paths"][0]
    else:
        for k in ("g_rows", "g_paths", "g_labels", "g_bits"):
            b[k] = b[k][:-1]
    with pytest.raises((SC.PopulationError, C.SRBError, AssertionError)):
        S.score_inputs("coco", axes, {"CUR": cur, "B": b})


def test_label_misalignment_is_refused():
    axes, q, g = synth_world()
    b = bits_npz(axes, q, g)
    b["g_labels"] = b["g_labels"].copy()
    b["g_labels"][0, 5] ^= 1
    with pytest.raises(C.SRBError):
        S.score_inputs("coco", axes, {"B": b})


@pytest.mark.parametrize("kind", ["both", "neither", "bits_value", "bits_width", "dna_range"])
def test_code_kind_refuses_bad_inputs(kind):
    axes, q, g = synth_world()
    z = bits_npz(axes, q, g)
    if kind == "both":
        z["q_dna"] = np.zeros((len(q), 15), np.int8)
        z["g_dna"] = np.zeros((len(g), 15), np.int8)
    elif kind == "neither":
        del z["q_bits"], z["g_bits"]
    elif kind == "bits_value":
        z["q_bits"] = z["q_bits"].copy()
        z["q_bits"][0, 0] = 2
    elif kind == "bits_width":
        z["q_bits"] = z["q_bits"][:, :29]
        z["g_bits"] = z["g_bits"][:, :29]
    else:
        del z["q_bits"], z["g_bits"]
        z["q_dna"] = np.full((len(q), 15), 4, np.int8)
        z["g_dna"] = np.zeros((len(g), 15), np.int8)
    with pytest.raises(C.SRBError):
        S.code_kind(z, "x")


def test_main_refuses_a_bio_projected_baseline(tmp_path):
    axes, q, g = synth_world()
    np.savez(tmp_path / "cur.npz", **dna_npz(axes, q, g))
    np.savez(tmp_path / "b.npz", **dna_npz(axes, q, g, seed=5))
    with pytest.raises(C.SRBError, match="native-bit"):
        S.main(["--current", f"CUR={tmp_path/'cur.npz'}", "--baseline", f"B={tmp_path/'b.npz'}", "--out", str(tmp_path / "o.json")])


def test_delta_is_current_minus_baseline_with_fixed_bootstrap():
    axes, q, g = synth_world(nq=30, ng=60)
    cur = bits_npz(axes, q, g)
    del cur["q_bits"], cur["g_bits"]
    o = axes["_labels"]
    # CURRENT: DNA built from the first label columns so equal labels -> near codes (better than a random baseline)
    cur["q_dna"] = np.repeat(o[q][:, :5], 3, axis=1).astype(np.int8)
    cur["g_dna"] = np.repeat(o[g][:, :5], 3, axis=1).astype(np.int8)
    b = bits_npz(axes, q, g, seed=11)
    res, perq = S.score_inputs("coco", axes, {"CUR": cur, "B": b})
    rows, counts = S.bootstrap_table(perq, "CUR", ["B"])
    r = rows["B"]["A/O/ap"]
    a = [x for x, y in zip(perq["CUR"]["A/O/ap"], perq["B"]["A/O/ap"]) if x is not None and y is not None]
    bb = [y for x, y in zip(perq["CUR"]["A/O/ap"], perq["B"]["A/O/ap"]) if x is not None and y is not None]
    assert r["diff"] == pytest.approx(np.mean(a) - np.mean(bb), abs=1e-12)
    assert r["n_boot"] == 1000 and r["seed"] == 0
    assert r == SM.paired_bootstrap(perq["CUR"]["A/O/ap"], perq["B"]["A/O/ap"], n_boot=1000, seed=0)
    c = counts["A/O/ap"]
    assert c["interval_above_0"] + c["interval_below_0"] + c["interval_contains_0"] + c["na"] == 1


def test_main_writes_labels_and_refuses_overwrite(tmp_path, monkeypatch):
    axes, q, g = synth_world()
    monkeypatch.setattr(AX, "build_axes", lambda ds: axes)
    np.savez(tmp_path / "cur.npz", **dna_npz(axes, q, g))
    np.savez(tmp_path / "b.npz", **bits_npz(axes, q, g))
    out = tmp_path / "o.json"
    argv = ["--current", f"CUR={tmp_path/'cur.npz'}", "--baseline", f"B={tmp_path/'b.npz'}", "--out", str(out)]
    assert S.main(argv) == 0
    res = json.loads(out.read_text())
    assert res["label"] == C.LABEL and res["delta"] == "CUR - baseline"
    assert res["non_inferiority"].startswith("not tested")
    assert "O-p" in res["sensitivity_axes"]
    assert (tmp_path / "o_perquery.npz").exists() and not (tmp_path / "o.json.tmp").exists()
    with pytest.raises(C.SRBError, match="exists"):
        S.main(argv)


# ----------------------------------------------------------------------------------------------- extraction (fakes)
class FakeModel(torch.nn.Module):
    def __init__(self, W):
        super().__init__()
        self.W = torch.as_tensor(W, dtype=torch.float32)

    def forward(self, x):
        return {"continuous_code": x @ self.W}


class CountingBuilder:
    def __init__(self, W):
        self.W, self.calls = W, 0

    def __call__(self, payload):
        self.calls += 1
        return FakeModel(self.W)


def fake_env(tmp_path, monkeypatch, method="oh", epoch=199, cfg=None, nq=10, ng=30, recorded="auto", role="final"):
    """Fake cache (meta, image ids, rows, features), checkpoint, template and manifest. The listed role is `role`
    (default: OH final = the pilot); the other role is same_as_estar."""
    paths, lab = D.train_split("coco")
    qi, gi = np.arange(nq), np.arange(nq, nq + ng)
    extra = list(range(nq + ng, nq + ng + 5))
    cache_paths = [paths[i] for i in np.r_[gi[::-1], extra, qi]]          # shuffled cache order
    image_ids = cache_paths
    idx = {p: i for i, p in enumerate(image_ids)}
    opt_rows = np.asarray(sorted(idx[paths[i]] for i in gi), np.int64)
    all_rows = np.asarray(sorted(idx[paths[i]] for i in np.r_[qi, gi]), np.int64)
    sub = tmp_path / "cache"
    sub.mkdir()
    (sub / "image_ids.json").write_text(json.dumps(image_ids))
    np.save(sub / "opt_train_rows.npy", opt_rows)
    np.save(sub / "train_all_rows.npy", all_rows)
    feats = RNG.standard_normal((len(image_ids), C.D_IN)).astype(np.float16)
    np.save(sub / "visual_global.f16.npy", feats)
    monkeypatch.setattr(C, "EXPECTED_IDENTITY", {**C.EXPECTED_IDENTITY, "N": len(image_ids)})
    meta = {"backbone": "openai/clip-vit-base-patch16", "dtype": "float16", "D_proj": "512", "N": str(len(image_ids)),
            "hf_provenance": {"model_revision": C.EXPECTED_IDENTITY["model_revision"]},
            "canonical_transform": C.EXPECTED_IDENTITY["canonical_transform"],
            "image_normalize_mean": C.EXPECTED_IDENTITY["image_normalize_mean"],
            "image_normalize_std": C.EXPECTED_IDENTITY["image_normalize_std"]}
    (sub / "meta.json").write_text(json.dumps(meta))
    root = tmp_path / "params"
    leaf = root / f"u0_{method}_mscoco_30b_seed42/attempt_001/260916/{method}_mscoco_30b_P0s1_seed42_pX"
    leaf.mkdir(parents=True)
    ck = leaf / f"epoch_{epoch:03d}.pth"
    ck.write_bytes(b"fake-checkpoint-bytes")
    monkeypatch.setattr(C, "PARAMS_ROOT", str(root))
    tmpl = tmp_path / "template.npz"
    np.savez(tmpl, q_rows=qi.astype(np.int64), g_rows=gi.astype(np.int64), q_paths=np.asarray([paths[i] for i in qi]),
             g_paths=np.asarray([paths[i] for i in gi]), q_labels=lab[qi], g_labels=lab[gi],
             q_dna=np.zeros((nq, 15), np.int8), g_dna=np.zeros((ng, 15), np.int8))
    rec = C.sha(ck) if recorded == "auto" else recorded
    other = "estar" if role == "final" else "final"
    man = {"methods": {method: {role: {"status": "listed", "epoch": epoch, "path": str(ck), "recorded_sha256": rec},
                                other: {"status": "same_as_estar", "epoch": epoch}}},
           "substitute_features": {"path": str(sub / "visual_global.f16.npy"), "image_ids": str(sub / "image_ids.json"),
                                   "image_ids_sha256": C.sha(sub / "image_ids.json"),
                                   "meta": str(sub / "meta.json"), "meta_sha256": C.sha(sub / "meta.json"),
                                   "opt_train_rows": str(sub / "opt_train_rows.npy"),
                                   "train_all_rows": str(sub / "train_all_rows.npy"),
                                   "opt_train_rows_sha256": C.sha_rows(opt_rows), "train_all_rows_sha256": C.sha_rows(all_rows)},
           "template": {"path": str(tmpl), "sha256": C.sha(tmpl)}}
    W = RNG.standard_normal((C.D_IN, C.N_BITS)).astype(np.float32)
    W[:, 3] = 0.0                                                         # bit 3 is exactly zero for every row
    cfg = cfg or {"method": method, "bit": 30, "seed": 42, "val_split_ratio": 0.1, "val_split_seed": 42, "max_epoch": 200}
    loader = lambda raw: {"config": cfg}                                  # noqa: E731
    builder = CountingBuilder(W)
    return man, loader, builder, feats, image_ids, (qi, gi), W


def test_extract_fake_end_to_end(tmp_path, monkeypatch):
    man, loader, builder, feats, ids, (qi, gi), W = fake_env(tmp_path, monkeypatch)
    out = tmp_path / "o.npz"
    side = EX.extract(man, "oh", "final", str(out), loader=loader, builder=builder)
    z = np.load(out)
    paths, _ = D.train_split("coco")
    pos = {p: i for i, p in enumerate(ids)}
    xq = np.asarray(feats[[pos[paths[i]] for i in qi]], np.float32)
    assert np.allclose(z["q_z"], xq @ W, atol=1e-4)
    assert z["q_bits"][:, 3].tolist() == [1] * len(qi) and z["q_bits_gt0"][:, 3].tolist() == [0] * len(qi)
    assert side["margin"]["query"]["exact_zero"] == len(qi) and side["margin"]["gallery"]["exact_zero"] == len(gi)
    assert side["recorded_sha256_match"] is True and side["config"]["max_epoch"] == 200
    assert side["protocol_last_epoch"] == 199 and side["is_protocol_last_epoch"] is True
    assert np.array_equal(z["q_rows"], qi) and np.array_equal(z["g_rows"], gi)
    assert json.loads((tmp_path / "o.json").read_text())["npz_sha256"] == C.sha(out)


def test_extract_output_scores_through_srb_score(tmp_path, monkeypatch):
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch)
    out = tmp_path / "o.npz"
    EX.extract(man, "oh", "final", str(out), loader=loader, builder=builder)
    z = dict(np.load(out))
    assert S.code_kind(z, "oh")[0] == "bits"
    paths, _ = D.train_split("coco")
    SC.check_internal(z, paths, D.DS_ROOT["coco"], "oh")


@pytest.mark.parametrize("case", ["unlisted_role", "unknown_method", "sha_mismatch", "bad_bit", "bad_seed", "bad_method",
                                  "bad_val_ratio", "nonfinite", "exists", "forbidden_features"])
def test_extract_refusals_write_nothing(tmp_path, monkeypatch, case):
    man, loader, builder, feats, ids, _, W = fake_env(tmp_path, monkeypatch)
    method, role = "oh", "final"
    if case == "unlisted_role":
        role = "estar"
    elif case == "unknown_method":
        method = "dpsh"
    elif case == "sha_mismatch":
        man["methods"]["oh"]["final"]["recorded_sha256"] = "0" * 64
    elif case in ("bad_bit", "bad_seed", "bad_method", "bad_val_ratio"):
        cfg = {"method": "oh", "bit": 30, "seed": 42, "val_split_ratio": 0.1, "val_split_seed": 42}
        cfg.update({"bad_bit": {"bit": 64}, "bad_seed": {"seed": 43}, "bad_method": {"method": "cibhash"},
                    "bad_val_ratio": {"val_split_ratio": 0.0}}[case])
        loader = lambda p: {"config": cfg}   # noqa: E731
    elif case == "nonfinite":
        W2 = W.copy()
        W2[0, 0] = np.nan
        builder = lambda payload: FakeModel(W2)   # noqa: E731
    elif case == "exists":
        (tmp_path / "o.npz").write_bytes(b"old")
    else:
        man["substitute_features"]["path"] = str(tmp_path / "stageTA/out/quarantine_unread/x.npy")
    before = sorted(os.listdir(tmp_path))
    with pytest.raises(C.SRBError):
        EX.extract(man, method, role, str(tmp_path / "o.npz"), loader=loader, builder=builder)
    assert sorted(os.listdir(tmp_path)) == before


def test_extract_accepts_registry_alias_for_sdc(tmp_path, monkeypatch):
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch, method="sdc_paper", epoch=94, role="estar",
                                        cfg={"method": "sdc", "bit": 30, "seed": 42, "val_split_ratio": 0.1,
                                             "val_split_seed": 42})
    side = EX.extract(man, "sdc_paper", "estar", str(tmp_path / "o.npz"), loader=loader, builder=builder,
                      expect_features_sha=C.sha(man["substitute_features"]["path"]))
    assert side["config"]["method"] == "sdc"


@pytest.mark.parametrize("case", ["gallery_not_opt", "query_not_val"])
def test_split_membership_must_be_exact(tmp_path, monkeypatch, case):
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch)
    sub = man["substitute_features"]
    opt = np.load(sub["opt_train_rows"])
    allr = np.load(sub["train_all_rows"])
    if case == "gallery_not_opt":
        opt = opt[:-1]
    else:
        allr = np.r_[allr, 999]
    np.save(sub["opt_train_rows"], opt)
    np.save(sub["train_all_rows"], allr)
    sub["opt_train_rows_sha256"] = C.sha_rows(opt)
    sub["train_all_rows_sha256"] = C.sha_rows(allr)
    with pytest.raises(C.SRBError):
        EX.extract(man, "oh", "final", str(tmp_path / "o.npz"), loader=loader, builder=builder)


def test_row_index_hash_mismatch_is_refused(tmp_path, monkeypatch):
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch)
    man["substitute_features"]["opt_train_rows_sha256"] = "f" * 64
    with pytest.raises(C.SRBError, match="opt_train_rows_sha256"):
        EX.extract(man, "oh", "final", str(tmp_path / "o.npz"), loader=loader, builder=builder)


# ----------------------------------------------------------------------------------------------- OH anchor
def anchor_inputs(tmp_path, monkeypatch, flip=(), zero_rows=()):
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch)
    out = tmp_path / "new.npz"
    side = EX.extract(man, "oh", "final", str(out), loader=loader, builder=builder)
    new = dict(np.load(out))
    paths_q = SC.canonical_paths(new["q_paths"], D.DS_ROOT["coco"])
    paths_g = SC.canonical_paths(new["g_paths"], D.DS_ROOT["coco"])
    oq, og = C.gt0_bits(new["q_z"]).copy(), C.gt0_bits(new["g_z"]).copy()
    for (r, b) in flip:
        og[r, b] ^= 1
    perm = np.arange(len(paths_g))[::-1]                                  # old file in another row order
    old = {"heldout_raw_bits": oq, "heldout_image_ids": np.asarray(paths_q),
           "train_raw_bits": og[perm], "train_image_ids": np.asarray(paths_g)[perm]}
    audit = {"checkpoint_sha256": side["checkpoint_sha256"], "oh_cache": "/data/x"}
    return new, side, old, audit


def test_anchor_zero_flips_when_features_agree(tmp_path, monkeypatch):
    new, side, old, audit = anchor_inputs(tmp_path, monkeypatch)
    res = AN.compare(new, side, old, audit)
    g = res["gallery(opt_train)"]
    assert g["1_same_checkpoint_threshold__original_vs_substitute_feature_path__new_gt0_vs_old_gt0"]["flipped_bits"] == 0
    # bit 3 is exactly zero everywhere: rule change flips it inside the new features, and the mixed row shows it too
    assert g["2_rule_change_inside_new__new_gt0_vs_new_ge0"]["exact_zero"] == g["2_rule_change_inside_new__new_gt0_vs_new_ge0"]["n_rows"]
    assert g["3_mixed__new_ge0_vs_old_gt0"]["flipped_bits"] == g["3_mixed__new_ge0_vs_old_gt0"]["n_rows"]


def test_anchor_counts_injected_flips_after_row_alignment(tmp_path, monkeypatch):
    new, side, old, audit = anchor_inputs(tmp_path, monkeypatch, flip=((0, 1), (0, 2), (5, 7)))
    res = AN.compare(new, {**side, "epoch": 199}, old, audit)
    f = res["gallery(opt_train)"]["1_same_checkpoint_threshold__original_vs_substitute_feature_path__new_gt0_vs_old_gt0"]
    assert f["flipped_bits"] == 3 and f["rows_with_any_flip"] == 2 and f["flips_per_row_hist"] == {0: 28, 1: 1, 2: 1}


@pytest.mark.parametrize("case", ["sha", "ids", "epoch", "stored_bits"])
def test_anchor_refusals(tmp_path, monkeypatch, case):
    new, side, old, audit = anchor_inputs(tmp_path, monkeypatch)
    side = {**side, "epoch": 199}
    if case == "sha":
        audit = {**audit, "checkpoint_sha256": "0" * 64}
    elif case == "ids":
        old["train_image_ids"] = old["train_image_ids"].copy()
        old["train_image_ids"][0] = "images/train2014/COCO_train2014_999999999999.jpg"
    elif case == "epoch":
        side = {**side, "epoch": 169}
    else:
        new["g_bits"] = new["g_bits"].copy()
        new["g_bits"][0, 0] ^= 1
    with pytest.raises(C.SRBError):
        AN.compare(new, side, old, audit)


# ----------------------------------------------------------------------------------------------- CURRENT regression
def regress_inputs():
    axes, q, g = synth_world()
    z = dna_npz(axes, q, g)
    ref, perq = SC.score_model("coco", axes, z)
    ref = json.loads(json.dumps(ref))                                     # the JSON round trip of the real file
    ref_perq = {f"CUR::{k}": np.asarray([np.nan if x is None else x for x in v], np.float64) for k, v in perq.items()}
    return axes, z, ref, ref_perq


def test_regress_passes_on_identical_scores():
    axes, z, ref, ref_perq = regress_inputs()
    out = RG.regress("coco", axes, "CUR", z, ref, ref_perq)
    assert out["pass"] and out["n_differences"] == 0 and out["perquery_arrays_compared"] > 0


@pytest.mark.parametrize("case", ["value", "support", "na", "perquery", "n_query", "no_perquery"])
def test_regress_detects_differences(case):
    axes, z, ref, ref_perq = regress_inputs()
    if case == "value":
        ref["A"]["O"]["ap"] += 1e-12
    elif case == "support":
        ref["A"]["L"]["ap_n"] += 1
    elif case == "na":
        ref["A"]["graded"]["ndcg10"] = None
    elif case == "perquery":
        k = "CUR::A/O/ap"
        ref_perq[k] = ref_perq[k].copy()
        ref_perq[k][np.where(~np.isnan(ref_perq[k]))[0][0]] += 1e-9
    elif case == "n_query":
        ref["n_query"] += 1
    else:
        ref_perq = {}
    assert not RG.regress("coco", axes, "CUR", z, ref, ref_perq)["pass"]


# ----------------------------------------------------------------------------------------------- manifest
def fake_params(tmp_path, method, ests, epochs, refit):
    u0, leaf, _, _ = C.NAMES[method]
    base = tmp_path / "params" / f"u0_{u0}_mscoco_30b_seed42" / "attempt_001" / "260916"
    d = base / f"{leaf}_mscoco_30b_P0s1_seed42_pX"
    d.mkdir(parents=True)
    for e in epochs:
        (d / f"epoch_{e:03d}.pth").write_bytes(b"x")
    (base / f"{leaf}_mscoco_30b_P0refit_seed42_pX_e{refit}").mkdir()
    return d


def fake_records(tmp_path):
    """Fake SR cache index / meta files, template and OH audit for the manifest tests (no real artifact is read)."""
    sub = tmp_path / "cache"
    sub.mkdir(exist_ok=True)
    (sub / "meta.json").write_text(json.dumps({"backbone": "fake", "dtype": "float16"}))
    (sub / "image_ids.json").write_text(json.dumps(["a", "b", "c"]))
    np.save(sub / "opt_train_rows.npy", np.asarray([0, 1], np.int64))
    np.save(sub / "train_all_rows.npy", np.asarray([0, 1, 2], np.int64))
    tmpl = tmp_path / "template.npz"
    np.savez(tmpl, q_rows=np.asarray([2]), g_rows=np.asarray([0, 1]))
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"checkpoint": "/nowhere", "checkpoint_sha256": "0" * 64}))
    return {"sub_cache": str(sub), "template": str(tmpl), "oh_audit_path": str(audit)}


def test_manifest_estar_records_must_agree(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "PARAMS_ROOT", str(tmp_path / "params"))
    monkeypatch.setattr(C, "ESTAR", {"oh": 169})
    fake_params(tmp_path, "oh", 169, [164, 169, 199], refit=164)
    prov = tmp_path / "prov.json"
    prov.write_text(json.dumps({"cells": [{"cell": "u0_oh_mscoco_30b_seed42", "estar": 169, "candidates": 40}]}))
    with pytest.raises(C.SRBError, match="disagree"):
        MF.build(root=str(tmp_path / "params"), prov_path=str(prov), **fake_records(tmp_path))


def test_manifest_final_status_rules(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "PARAMS_ROOT", str(tmp_path / "params"))
    monkeypatch.setattr(C, "ESTAR", {"crovca": 4, "mls3rduh": 149, "cimon": 139})
    fake_params(tmp_path, "crovca", 4, [4], refit=4)
    fake_params(tmp_path, "mls3rduh", 149, [144, 149], refit=149)
    fake_params(tmp_path, "cimon", 139, [134, 139, 149], refit=139)
    prov = tmp_path / "prov.json"
    prov.write_text(json.dumps({"cells": [{"cell": f"u0_{m}_mscoco_30b_seed42", "estar": e, "candidates": 1}
                                          for m, e in (("crovca", 4), ("mls3rduh", 149), ("cimon", 139))]}))
    monkeypatch.setattr(MF, "CITED_VAL", {"crovca": (0, 0), "mls3rduh": (0, 0), "cimon": (0, 0)})
    man = MF.build(root=str(tmp_path / "params"), prov_path=str(prov), **fake_records(tmp_path))
    assert man["methods"]["crovca"]["final"]["status"] == "NA"
    assert man["methods"]["mls3rduh"]["final"]["status"] == "same_as_estar"
    assert man["methods"]["cimon"]["final"]["status"] == "listed" and man["methods"]["cimon"]["final"]["epoch"] == 149
    assert man["n_listed_checkpoints"] == 4


def test_template_touching_official_rows_is_refused(tmp_path, monkeypatch):
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch)
    paths, _ = D.train_split("coco")
    real = D.official_paths
    monkeypatch.setattr(D, "official_paths", lambda ds: real(ds) | {paths[3]})   # pretend one query row is official
    with pytest.raises(C.SRBError, match="official"):
        EX.extract(man, "oh", "final", str(tmp_path / "o.npz"), loader=loader, builder=builder)


# ----------------------------------------------------------------------------------------------- §2 identity (22:51 audit)
def test_within_gallery_id_swap_is_refused_before_inference(tmp_path, monkeypatch):
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch)
    p = man["substitute_features"]["image_ids"]
    lst = json.loads(open(p).read())
    g = set(np.load(man["template"]["path"])["g_paths"].tolist())
    i, j = [k for k, x in enumerate(lst) if x in g][:2]
    lst[i], lst[j] = lst[j], lst[i]                     # same set, same gallery membership, different name <-> row
    with open(p, "w") as f:
        f.write(json.dumps(lst))
    with pytest.raises(C.SRBError, match="image_ids.json: sha256"):
        EX.extract(man, "oh", "final", str(tmp_path / "o.npz"), loader=loader, builder=builder)
    assert builder.calls == 0 and not (tmp_path / "o.npz").exists()


@pytest.mark.parametrize("case", ["meta_bytes", "meta_revision", "meta_dtype", "meta_n"])
def test_meta_bytes_and_declared_identity(tmp_path, monkeypatch, case):
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch)
    sub = man["substitute_features"]
    meta = json.loads(open(sub["meta"]).read())
    if case == "meta_bytes":
        meta["extra"] = 1                                 # bytes change, manifest sha unchanged
    else:
        if case == "meta_revision":
            meta["hf_provenance"]["model_revision"] = "0" * 40
        elif case == "meta_dtype":
            meta["dtype"] = "float32"
        else:
            meta["N"] = "46"
    with open(sub["meta"], "w") as f:
        f.write(json.dumps(meta))
    if case != "meta_bytes":
        sub["meta_sha256"] = C.sha(sub["meta"])          # a declared (hash-consistent) but wrong identity
    with pytest.raises(C.SRBError):
        EX.extract(man, "oh", "final", str(tmp_path / "o.npz"), loader=loader, builder=builder)
    assert builder.calls == 0


@pytest.mark.parametrize("key", ["image_ids_sha256", "meta_sha256", "opt_train_rows_sha256", "train_all_rows_sha256", "template"])
def test_missing_required_hash_is_an_error(tmp_path, monkeypatch, key):
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch)
    if key == "template":
        del man["template"]["sha256"]
    else:
        del man["substitute_features"][key]
    with pytest.raises(C.SRBError, match="required|missing"):
        EX.extract(man, "oh", "final", str(tmp_path / "o.npz"), loader=loader, builder=builder)
    assert builder.calls == 0


def test_template_bytes_replaced_is_refused(tmp_path, monkeypatch):
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch)
    z = dict(np.load(man["template"]["path"]))
    z["extra"] = np.zeros(1)                            # harmless extra key: the bytes now differ from the manifest sha
    np.savez(man["template"]["path"], **z)
    with pytest.raises(C.SRBError, match="template: sha256"):
        EX.extract(man, "oh", "final", str(tmp_path / "o.npz"), loader=loader, builder=builder)


def test_non_pilot_needs_the_pilot_feature_identity_and_refuses_a_replaced_feature_file(tmp_path, monkeypatch):
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch, method="cimon", epoch=139, role="estar")
    with pytest.raises(C.SRBError, match="expected substitute-feature"):
        EX.extract(man, "cimon", "estar", str(tmp_path / "o.npz"), loader=loader, builder=builder)
    pilot_sha = C.sha(man["substitute_features"]["path"])
    f = np.load(man["substitute_features"]["path"])
    f[0, 0] += 1
    np.save(man["substitute_features"]["path"], f)      # replaced after the pilot observed it
    with pytest.raises(C.SRBError, match="features: sha256"):
        EX.extract(man, "cimon", "estar", str(tmp_path / "o.npz"), loader=loader, builder=builder, expect_features_sha=pilot_sha)
    assert builder.calls == 0


def test_feature_dtype_and_shape_are_checked(tmp_path, monkeypatch):
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch)
    f = np.load(man["substitute_features"]["path"]).astype(np.float32)
    np.save(man["substitute_features"]["path"], f)
    with pytest.raises(C.SRBError, match="feature array"):
        EX.extract(man, "oh", "final", str(tmp_path / "o.npz"), loader=loader, builder=builder)
    assert builder.calls == 0


def test_checkpoint_bytes_loaded_are_the_bytes_hashed(tmp_path, monkeypatch):
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch, recorded="pending")
    seen = []

    def spy(raw):
        seen.append(hashlib.sha256(raw).hexdigest())
        return loader(raw)
    side = EX.extract(man, "oh", "final", str(tmp_path / "o.npz"), loader=spy, builder=builder)
    assert seen == [side["checkpoint_sha256"]] and side["recorded_sha256_match"] is None
    assert side["checkpoint_sha256_status"].startswith("newly observed")
    assert side["features_sha256_status"].startswith("observed in this pilot")


def test_checkpoint_replaced_against_a_record_is_refused_before_load(tmp_path, monkeypatch):
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch)
    open(man["methods"]["oh"]["final"]["path"], "wb").write(b"other-bytes")
    calls = []
    with pytest.raises(C.SRBError, match="checkpoint: sha256"):
        EX.extract(man, "oh", "final", str(tmp_path / "o.npz"), loader=lambda raw: calls.append(1), builder=builder)
    assert calls == [] and builder.calls == 0


def test_production_entry_refuses_a_synthetic_sr_src(tmp_path):
    """The real-data guard (audit hook) makes this test unable to read any real artifact even if the check were removed."""
    import shutil, subprocess, sys
    fake = tmp_path / "fake_sr"
    fake.mkdir()
    for f in ("sr_axes.py", "sr_data.py", "sr_metrics.py", "sr_score.py", "sr_text.py"):
        shutil.copy2(os.path.join(C.PROD_SR, f), fake / f)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["SR_SRC"] = str(fake)
    man = tmp_path / "m.json"
    man.write_text("{}")
    guard = ("import sys, runpy\n"
             "BLOCK = ('/home/yschoi/GroundedDNA/dataset', '/home/yschoi/gdna_cache_dense', '/data/',\n"
             "         '/home/yschoi/GroundedDNA/params_baseline_d6', '/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/out')\n"
             "def hook(ev, args):\n"
             "    if ev == 'open' and isinstance(args[0], str) and args[0].startswith(BLOCK):\n"
             "        raise PermissionError('real-data guard: ' + args[0])\n"
             "sys.addaudithook(hook)\n"
             f"sys.argv = ['srb_extract.py', '--manifest', {str(man)!r}, '--method', 'oh', '--role', 'final', '--out', {str(tmp_path / 'o.npz')!r}]\n"
             f"runpy.run_path({os.path.join(os.path.dirname(EX.__file__), 'srb_extract.py')!r}, run_name='__main__')\n")
    r = subprocess.run([sys.executable, "-I", "-c", guard], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "production directory" in r.stderr and "real-data guard" not in r.stderr


# ----------------------------------------------------------------------------------------------- §3 anchor linking
def linked_files(tmp_path, monkeypatch):
    new, side, old, audit = anchor_inputs(tmp_path, monkeypatch)
    new_path = tmp_path / "new.npz"                                  # written by extract; side holds its sha
    old_path = tmp_path / "old.npz"
    np.savez(old_path, **old)
    audit = {**audit, "output_sha256": C.sha(old_path)}
    return new_path, side, old_path, audit


def test_anchor_linked_inputs_pass(tmp_path, monkeypatch):
    new_path, side, old_path, audit = linked_files(tmp_path, monkeypatch)
    new, old = AN.load_linked(new_path, side, old_path, audit)
    assert AN.compare(new, side, old, audit)["checkpoint_sha256"] == side["checkpoint_sha256"]


@pytest.mark.parametrize("case", ["other_new_npz", "other_old_npz", "no_new_record", "no_old_record"])
def test_anchor_refuses_unlinked_npz(tmp_path, monkeypatch, case):
    new_path, side, old_path, audit = linked_files(tmp_path, monkeypatch)
    if case == "other_new_npz":                                     # well-formed npz, original sidecar attached
        z = dict(np.load(new_path))
        z["g_bits_gt0"] = z["g_bits_gt0"].copy()
        z["g_bits_gt0"][0, 0] ^= 1
        z["g_z"] = z["g_z"].copy()
        z["g_z"][0, 0] = -z["g_z"][0, 0] if z["g_z"][0, 0] != 0 else 1.0
        np.savez(new_path, **z)
    elif case == "other_old_npz":
        z = dict(np.load(old_path))
        z["train_raw_bits"] = z["train_raw_bits"].copy()
        z["train_raw_bits"][0, 0] ^= 1
        np.savez(old_path, **z)
    elif case == "no_new_record":
        side = {k: v for k, v in side.items() if k != "npz_sha256"}
    else:
        audit = {k: v for k, v in audit.items() if k != "output_sha256"}
    with pytest.raises(C.SRBError):
        AN.load_linked(new_path, side, old_path, audit)


@pytest.mark.parametrize("case", ["missing_key", "bad_shape", "bit_value", "nonfinite_z"])
def test_anchor_checks_keys_shapes_and_values(tmp_path, monkeypatch, case):
    new, side, old, audit = anchor_inputs(tmp_path, monkeypatch)
    if case == "missing_key":
        del old["heldout_raw_bits"]
    elif case == "bad_shape":
        old["train_raw_bits"] = old["train_raw_bits"][:, :29]
    elif case == "bit_value":
        old["train_raw_bits"] = old["train_raw_bits"].astype(np.int64)
        old["train_raw_bits"][0, 0] = 2
    else:
        new["q_z"] = new["q_z"].copy()
        new["q_z"][0, 0] = np.nan
    with pytest.raises(C.SRBError):
        AN.compare(new, side, old, audit)


# ----------------------------------------------------------------------------------------------- §4 regress / score
@pytest.mark.parametrize("key", ["A/O/ap", "A/O-p/ap", "A/A/ap", "A/L/ap", "A/graded/ndcg10", "A/graded/ndcg100", "A/graded/ndcg1000"])
def test_regress_fails_when_any_required_key_is_missing(key):
    axes, z, ref, ref_perq = regress_inputs()
    del ref_perq[f"CUR::{key}"]
    out = RG.regress("coco", axes, "CUR", z, ref, ref_perq)
    assert not out["pass"] and any("required key missing" in d for d in out["differences"])


def test_regress_fails_with_only_one_array_left_and_with_an_extra_key():
    axes, z, ref, ref_perq = regress_inputs()
    only = {"CUR::A/graded/ndcg10": ref_perq["CUR::A/graded/ndcg10"]}
    assert not RG.regress("coco", axes, "CUR", z, ref, only)["pass"]
    extra = {**ref_perq, "CUR::A/O/p10": ref_perq["CUR::A/O/ap"]}
    out = RG.regress("coco", axes, "CUR", z, ref, extra)
    assert not out["pass"] and any("unexpected key" in d for d in out["differences"])


def test_regress_p10_p100_are_the_only_explicit_exclusions_and_array_diff_is_reported():
    axes, z, ref, ref_perq = regress_inputs()
    out = RG.regress("coco", axes, "CUR", z, ref, ref_perq)
    assert out["pass"] and out["perquery_arrays_compared"] == out["perquery_required"] == 7
    assert "p10" in out["not_compared"] and out["max_abs_diff_arrays"] == 0.0
    k = "CUR::A/L/ap"
    ref_perq[k] = ref_perq[k].copy()
    ref_perq[k][np.where(~np.isnan(ref_perq[k]))[0][0]] += 1e-6
    out = RG.regress("coco", axes, "CUR", z, ref, ref_perq)
    assert not out["pass"] and out["max_abs_diff_arrays"] == pytest.approx(1e-6, rel=1e-3)


def ref_files(tmp_path, models=("CUR", "OTHER")):
    axes, z, ref_model, ref_perq = regress_inputs()
    codes = tmp_path / "codes.npz"
    np.savez(codes, **z)
    cs = C.sha(codes)
    ref = {"dataset": "coco", "inputs": {m: {"sha256": cs if m == "CUR" else "0" * 64} for m in models},
           "models": {m: ref_model for m in models}}
    js = tmp_path / "ref.json"
    js.write_text(json.dumps(ref))
    pq = tmp_path / "ref_perquery.npz"
    np.savez(pq, **{k.replace("CUR::", f"{m}::"): v for m in models for k, v in ref_perq.items()})
    rec = tmp_path / "record.txt"
    rec.write_text(f"{C.sha(js)}  ref.json\n")
    return axes, dict(json=str(js), json_sha=C.sha(js), perq=str(pq), perq_sha=C.sha(pq), record=str(rec),
                      codes=str(codes), codes_sha=cs)


def call_ref(f):
    return RG.load_reference(f["json"], f["json_sha"], f["perq"], f["perq_sha"], f["record"], f["codes"], f["codes_sha"], name="CUR")


def test_load_reference_accepts_the_identified_pair(tmp_path):
    axes, f = ref_files(tmp_path)
    ref, perq, z = call_ref(f)
    assert RG.regress("coco", axes, "CUR", z, ref["models"]["CUR"], perq)["pass"]


@pytest.mark.parametrize("case", ["json_sha", "not_in_record", "perq_sha", "codes_sha", "dataset", "input_sha",
                                  "mixed_pair", "values_not_reproduced", "perq_not_own"])
def test_load_reference_refusals(tmp_path, case):
    axes, f = ref_files(tmp_path)
    if case == "json_sha":
        f["json_sha"] = "0" * 64
    elif case == "not_in_record":
        open(f["record"], "w").write("")
    elif case == "perq_sha":
        f["perq_sha"] = "0" * 64
    elif case == "codes_sha":
        f["codes_sha"] = "0" * 64
    elif case in ("dataset", "input_sha", "values_not_reproduced"):
        ref = json.loads(open(f["json"]).read())
        if case == "dataset":
            ref["dataset"] = "nus"
        elif case == "input_sha":
            ref["inputs"]["CUR"]["sha256"] = "1" * 64
        else:
            ref["models"]["CUR"]["A"]["O"]["ap"] += 1e-9
        open(f["json"], "w").write(json.dumps(ref))
        f["json_sha"] = C.sha(f["json"])
        open(f["record"], "w").write(f"{f['json_sha']}  ref.json\n")
    elif case == "mixed_pair":                          # a per-query file of another run (different model set)
        other = dict(np.load(f["perq"]))
        other = {k: v for k, v in other.items() if not k.startswith("OTHER::")}
        np.savez(f["perq"], **other)
        f["perq_sha"] = C.sha(f["perq"])
    else:
        import shutil
        alt = tmp_path / "alt_perquery.npz"
        shutil.copy2(f["perq"], alt)
        f["perq"] = str(alt)
    with pytest.raises(C.SRBError):
        call_ref(f)


@pytest.mark.parametrize("case", ["nan", "half", "four", "width", "rows", "bits_nan", "bits_two"])
def test_code_kind_value_dims_and_rows(case):
    axes, q, g = synth_world()
    if case.startswith("bits"):
        z = bits_npz(axes, q, g)
        z["q_bits"] = z["q_bits"].astype(float)
        z["q_bits"][0, 0] = np.nan if case == "bits_nan" else 2
    else:
        z = dna_npz(axes, q, g)
        if case in ("nan", "half"):
            z["q_dna"] = z["q_dna"].astype(float)
            z["q_dna"][0, 0] = np.nan if case == "nan" else 0.5
        elif case == "four":
            z["g_dna"] = z["g_dna"].copy()
            z["g_dna"][0, 0] = 4
        elif case == "width":
            z["q_dna"] = z["q_dna"][:, :14]
        else:
            z["g_dna"] = z["g_dna"][:-1]
    with pytest.raises(C.SRBError):
        S.code_kind(z, "x")


def test_regress_reports_a_differing_na_mask():
    axes, z, ref, ref_perq = regress_inputs()
    k = "CUR::A/O/ap"
    ref_perq[k] = ref_perq[k].copy()
    ref_perq[k][np.where(~np.isnan(ref_perq[k]))[0][0]] = np.nan
    out = RG.regress("coco", axes, "CUR", z, ref, ref_perq)
    assert not out["pass"] and any("NA mask differs" in d for d in out["differences"])
    assert out["max_abs_diff_arrays"] == float("inf")


def test_manifest_declared_identity_must_match_the_meta_read(tmp_path, monkeypatch):
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch)
    ident = C.meta_identity(json.loads(open(man["substitute_features"]["meta"]).read()))
    man["substitute_features"]["declared_identity"] = ident
    EX.extract(man, "oh", "final", str(tmp_path / "ok.npz"), loader=loader, builder=builder)
    man["substitute_features"]["declared_identity"] = {**ident, "dtype": "float32"}
    with pytest.raises(C.SRBError, match="declared identity"):
        EX.extract(man, "oh", "final", str(tmp_path / "o.npz"), loader=loader, builder=builder)


# ----------------------------------------------------------------------------------------------- supervision early feedback
def test_image_ids_row_count_must_match_meta_n(tmp_path, monkeypatch):
    """meta N is right (identity passes) but image_ids holds one more (hash-consistent) row -> refused before inference."""
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch)
    sub = man["substitute_features"]
    lst = json.loads(open(sub["image_ids"]).read())
    paths, _ = D.train_split("coco")
    lst.append(paths[200])                               # an extra train row, outside the population
    with open(sub["image_ids"], "w") as f:
        f.write(json.dumps(lst))
    sub["image_ids_sha256"] = C.sha(sub["image_ids"])
    with pytest.raises(C.SRBError, match="rows"):
        EX.extract(man, "oh", "final", str(tmp_path / "o.npz"), loader=loader, builder=builder)
    assert builder.calls == 0


def test_regress_cli_normal_and_failure_paths_with_stubbed_readers(tmp_path, monkeypatch):
    axes, z, ref_model, ref_perq = regress_inputs()
    ref = {"models": {"CURRENT_s42": ref_model}}
    perq = {k.replace("CUR::", "CURRENT_s42::"): v for k, v in ref_perq.items()}
    monkeypatch.setattr(RG, "load_reference", lambda *a, **k: (ref, perq, z))
    monkeypatch.setattr(RG.AX, "build_axes", lambda ds, *a, **k: axes)
    out = tmp_path / "r.json"
    assert RG.main(["--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["pass"] and "max_abs_diff_arrays" in res and res["inputs"]["ref_perquery"]["status"].startswith("newly observed")
    bad = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in perq.items()}
    k = "CURRENT_s42::A/O/ap"
    bad[k][np.where(~np.isnan(bad[k]))[0][0]] += 1e-6
    monkeypatch.setattr(RG, "load_reference", lambda *a, **kw: (ref, bad, z))
    out2 = tmp_path / "r2.json"
    assert RG.main(["--out", str(out2)]) == 1 and not json.loads(out2.read_text())["pass"]
    with pytest.raises(C.SRBError, match="exists"):
        RG.main(["--out", str(out)])


def test_anchor_cli_writes_linked_result(tmp_path, monkeypatch):
    new_path, side, old_path, audit = linked_files(tmp_path, monkeypatch)
    sp, ap_ = tmp_path / "side.json", tmp_path / "audit.json"
    sp.write_text(json.dumps(side))
    ap_.write_text(json.dumps(audit))
    out = tmp_path / "a.json"
    assert AN.main(["--new", str(new_path), "--new_sidecar", str(sp), "--old", str(old_path), "--old_audit", str(ap_), "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["inputs"]["new"]["sha256"] == side["npz_sha256"] and "dependencies" in res
    audit["output_sha256"] = "0" * 64
    ap_.write_text(json.dumps(audit))
    with pytest.raises(C.SRBError):
        AN.main(["--new", str(new_path), "--new_sidecar", str(sp), "--old", str(old_path), "--old_audit", str(ap_), "--out", str(tmp_path / "b.json")])


def test_extract_cli_with_stubbed_loader_and_builder(tmp_path, monkeypatch):
    import functools
    man, loader, builder, *_ = fake_env(tmp_path, monkeypatch)
    mp = tmp_path / "man.json"
    mp.write_text(json.dumps(man))
    monkeypatch.setattr(EX, "extract", functools.partial(EX.extract, loader=loader, builder=builder))
    out = tmp_path / "o.npz"
    assert EX.main(["--manifest", str(mp), "--method", "oh", "--role", "final", "--out", str(out)]) == 0
    side = json.loads((tmp_path / "o.json").read_text())
    assert side["npz_sha256"] == C.sha(out) and "dependencies" in side
