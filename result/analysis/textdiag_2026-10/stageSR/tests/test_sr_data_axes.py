"""V7 ID alignment, lexicon source / freeze checks, text rules, axes, and the scorer on SYNTHETIC codes built from the
train-split annotations (no model, no checkpoint)."""
import hashlib
import json
import os
import sys

import numpy as np
import pytest

import sr_data as D
import sr_text as T
import sr_axes as AX
import sr_score as SC
import build_lexicons as BL

REAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WT = "/home/yschoi/gdna_textdiag"


def _sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------------------------------------------------------------- V7 alignment
@pytest.mark.parametrize("ds", ["coco", "nus", "flickr"])
def test_v7_cache_train_alignment(ds):
    tr, lab = D.train_split(ds)
    ids = D.cache_ids(ds)
    assert len(tr) == D.N_TRAIN[ds] and ids[:len(tr)] == tr
    assert not (set(tr) & D.official_query_paths(ds))
    assert not (set(tr) & D.official_db_only_paths(ds))
    assert D.train_cache_paths(ds) == tr
    opt = D.opt_train_rows(ds)
    assert opt.max() < D.N_TRAIN[ds] and len(set(opt.tolist())) == len(opt)
    if ds == "flickr":                                     # extra DB rows exist in the cache but are never returned
        extra = ids[len(tr):]
        assert len(extra) == 1500 and set(extra) <= D.official_db_only_paths(ds)
        assert not (set(extra) & set(D.train_cache_paths(ds)))


@pytest.mark.slow
def test_v7_coco_captions_cover_train():
    tr, _ = D.train_split("coco")
    caps = D.coco_captions(tr)
    n = [len(c) for c in caps.values()]
    assert len(caps) == 10000 and min(n) >= 5 and max(n) <= 7


@pytest.mark.slow
def test_coco_columns_match_instances_on_train_rows():
    tr, lab = D.train_split("coco")
    names = D.coco_category_names_alphabetical()
    want = {D.coco_key(p): i for i, p in enumerate(tr)}
    sets = [set() for _ in tr]
    for split, path in D.INSTANCES.items():
        with open(path) as f:
            d = json.load(f)
        cid = {c["id"]: c["name"] for c in d["categories"]}
        for a in d["annotations"]:
            k = (split, int(a["image_id"]))
            if k in want:
                sets[want[k]].add(cid[a["category_id"]])
        del d
    for i, s in enumerate(sets):
        assert s == {names[j] for j in np.flatnonzero(lab[i])}, (tr[i], s)


# ---------------------------------------------------------------- lexicon source and freeze
def test_lexicon_rows_are_opt_train():
    paths, rows = BL.rows_for("opt_train")
    opt = D.opt_train_rows("coco")
    assert np.array_equal(np.sort(rows), np.sort(opt)), "lexicon rows are not the opt_train rows"
    val = np.setdiff1d(np.arange(D.N_TRAIN["coco"]), opt)
    assert not (set(rows.tolist()) & set(val.tolist()))


def test_lexicon_files_frozen():
    rec = json.load(open(os.path.join(REAL, "lexicon_sha256.json")))
    for name in ("lexicon_action.txt", "lexicon_action_excluded.txt", "lexicon_place.txt", "lexicon_place_excluded.txt"):
        assert _sha(os.path.join(REAL, name)) == rec[name], name
    meta = json.load(open(os.path.join(REAL, "lexicon_build", "candidates_meta.json")))
    assert meta["rows_source"] == "opt_train" and meta["n_images"] == 9000
    assert _sha(os.path.join(REAL, "lexicon_build", "candidates_meta.json")) == rec["candidates_meta_sha256"]


# ---------------------------------------------------------------- text rules
def test_text_rules():
    assert [T.normalise(w) for w in ("skies", "benches", "glasses", "boxes", "dogs", "bus", "grass", "tennis")] == \
        ["sky", "bench", "glass", "box", "dog", "bus", "grass", "tenni"]
    tk = T.tokens("A man on a tennis court with a racket in the living room.")
    u, b = T.place_candidates(tk)
    assert "court" in u and "tenni court" in b
    # contract rule: every -ing token stops the run, so "in the living room" yields no candidate (reported deviation:
    # the contract's bigram examples 'living room' / 'parking lot' cannot be generated); "room" is still MATCHED anywhere
    assert "room" not in u and "living room" not in b
    assert T.match_place(tk, {"room", "court"}, {"tenni court"}) == {"tenni court", "room"}
    tk2 = T.tokens("Two men sitting on a bench near the parking lot")
    u2, b2 = T.place_candidates(tk2)
    assert "bench" in u2 and "lot" not in u2          # "near the parking lot": parking (-ing) stops the run
    assert T.match_place(T.tokens("on the tennis court by the court"), {"court"}, {"tenni court"}) == {"tenni court", "court"}
    assert T.match_place(T.tokens("on the tennis court"), {"court"}, {"tenni court"}) == {"tenni court"}
    assert T.consensus([{"a", "b"}, {"a"}, {"c"}], 2) == {"a"}


def test_split_query_gallery_rejects_overlap():
    with pytest.raises(AssertionError):
        SC.split_query_gallery(["x", "y"], ["y", "z"], ["x", "y", "z"], "/r")
    q, g = SC.split_query_gallery(["x"], ["y", "z"], ["x", "y", "z"], "/r")
    assert q.tolist() == [0] and g.tolist() == [1, 2]


# ---------------------------------------------------------------- axes
@pytest.mark.parametrize("ds", ["nus", "flickr"])
def test_label_group_axes(ds):
    axes = AX.build_axes(ds, with_captions=False)
    lab = axes["_labels"]
    cols = D.NUS_COLUMNS if ds == "nus" else D.FLICKR_COLUMNS
    assert len(cols) == (21 if ds == "nus" else 24)
    total = sum(axes[g]["M"].sum() for g in ("object", "scene", "ambiguous"))
    assert total == lab.sum()
    assert all(axes[g]["provisional"] == (ds == "flickr") for g in ("object", "scene", "ambiguous"))


def test_graded_gain_semantics():
    axes = {"a": {"M": np.array([[1, 0], [1, 0], [0, 0]], bool)}, "b": {"M": np.array([[0, 1], [0, 0], [0, 1]], bool)}}
    gain, judged, cnt = AX.graded_gain(axes, ["a", "b"], np.array([0]), np.array([1, 2]))
    # row 0 vs 1: only axis a observed on both -> Jaccard 1 -> gain 1 (one observed axis can give 1 point)
    # row 0 vs 2: only axis b observed on both -> Jaccard 1
    assert gain.tolist() == [[1.0, 1.0]] and cnt.tolist() == [[1, 1]] and judged.all()
    gain, judged, cnt = AX.graded_gain(axes, ["a", "b"], np.array([2]), np.array([1]))
    assert not judged.any() and cnt.tolist() == [[0]]           # no axis observed on both -> not judged (not 0)


@pytest.mark.slow
def test_coco_axes():
    axes = AX.build_axes("coco")
    assert axes["O"]["M"].shape == (10000, 80) and axes["O-p"]["M"].shape == (10000, 79)
    assert "person" not in axes["O-p"]["vocab"]
    for n in ("A", "L", "A1", "L1"):
        cov = AX.observed(axes[n]).mean()
        assert 0.05 < cov <= 1.0, (n, cov)
    assert (axes["A1"]["M"] >= axes["A"]["M"]).all() and (axes["L1"]["M"] >= axes["L"]["M"]).all()


# ---------------------------------------------------------------- scorer on synthetic codes (V5 sanity + compat)
def _synthetic_npz(ds, axes, kind, rng):
    lab = axes["_labels"]
    q = np.arange(0, 60)
    g = np.arange(100, 700)
    N = lab.shape[0]
    dna = rng.integers(0, 4, (N, 15)).astype(np.int8)
    if kind == "oracle":                                   # slot 1 codon = hash of the object-group label pattern
        M = axes["object"]["M"] if ds != "coco" else axes["O"]["M"]
        top = np.where(M.any(1), M.argmax(1), 63) % 64
        dna[:, 3] = top // 16
        dna[:, 4] = (top // 4) % 4
        dna[:, 5] = top % 4
    paths = np.asarray(axes["_paths"])
    return {"q_rows": q, "g_rows": g, "q_paths": paths[q], "g_paths": paths[g], "q_dna": dna[q], "g_dna": dna[g],
            "q_slot": dna[q].reshape(-1, 5, 3), "g_slot": dna[g].reshape(-1, 5, 3),
            "q_labels": lab[q], "g_labels": lab[g]}


def test_score_model_synthetic_nus():
    rng = np.random.default_rng(0)
    axes = AX.build_axes("nus", with_captions=False)
    res_o, perq = SC.score_model("nus", axes, _synthetic_npz("nus", axes, "oracle", rng))
    res_r, _ = SC.score_model("nus", axes, _synthetic_npz("nus", axes, "random", np.random.default_rng(1)))
    b = res_o["B"]["slot1/object"]
    assert b["ap"] > b["ap_chance"] + 0.05, b              # V5 sanity: the oracle slot beats chance on its axis
    assert res_o["B"]["slot1/object"]["ap_n"] > 0 and "slot1/selectivity(object|scene)" in res_o["pairs"]
    assert res_r["A"]["object"]["ap"] is not None          # random code: reported, not asserted to any value
    assert res_o["provisional"] is False


def test_compat_equals_evaluate_retrieval():
    sys.path.insert(0, WT)
    from evaluation_siglip2 import evaluate_retrieval
    rng = np.random.default_rng(2)
    axes = AX.build_axes("nus", with_captions=False)
    z = _synthetic_npz("nus", axes, "random", rng)
    leg = evaluate_retrieval({"base_indices": z["q_dna"].astype(np.int64), "multi_hot_labels": z["q_labels"].astype(np.int64)},
                             {"base_indices": z["g_dna"].astype(np.int64), "multi_hot_labels": z["g_labels"].astype(np.int64)},
                             distance_mode="base", precision_at_k_list=(10,), map_at_r=5000)
    got = SC.compat(z, leg["mAP_at_R"])
    assert got["pass"] and got["abs_diff"] <= 1e-12, got
