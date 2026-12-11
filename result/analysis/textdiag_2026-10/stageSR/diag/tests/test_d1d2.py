"""D-1 / D-2 on synthetic instance tables and synthetic codes (no real annotation file, no real code file)."""
import math

import numpy as np
import pytest

import diag_d1d2 as DG
import sr_score as SC

CATS = {1: "dog", 2: "cat", 3: "person", 5: "car"}       # category ids are not consecutive on purpose
VOCAB = sorted(CATS.values())                             # SR O columns are alphabetical names


def path(split, iid):
    return f"images/{split}/COCO_{split}_{iid:012d}.jpg"


def ann(iid, cid, area, crowd=0):
    return {"image_id": iid, "category_id": cid, "area": area, "iscrowd": crowd}


def tables(entries):
    """entries: {(split, iid): [ann, ...]} -> loader(split)."""
    def loader(split):
        images = {iid for (s, iid) in entries if s == split}
        anns = {}
        for (s, iid), lst in entries.items():
            if s == split:
                anns[iid] = lst
        return images, anns, dict(CATS)
    return loader


def test_main_object_rule():
    assert DG.main_object([ann(1, 2, 10.0), ann(1, 1, 50.0)]) == 1                  # largest area
    assert DG.main_object([ann(1, 2, 50.0), ann(1, 1, 50.0)]) == 1                  # tie -> smaller category id
    assert DG.main_object([ann(1, 3, 900.0, crowd=1), ann(1, 2, 5.0)]) == 2         # crowd ignored
    assert DG.main_object([ann(1, 3, 900.0, crowd=1)]) is None                      # no non-crowd instance
    assert DG.main_object([]) is None


def test_split_routing_and_input_errors():
    ent = {("train2014", 7): [ann(7, 1, 3.0)], ("val2014", 7): [ann(7, 2, 3.0)]}
    m, r, _ = DG.main_objects([path("train2014", 7), path("val2014", 7)], tables(ent))
    assert m.tolist() == [1, 2] and r == ["ok", "ok"]                               # same id, each split's own file
    with pytest.raises(DG.DiagError, match="missing"):
        DG.main_objects([path("train2014", 8)], tables(ent))                       # missing id = input error
    with pytest.raises(DG.DiagError, match="not a COCO"):
        DG.main_objects(["images/other/x.jpg"], tables(ent))


def test_no_instance_image_is_excluded_not_an_error():
    ent = {("train2014", 9): []}
    m, r, _ = DG.main_objects([path("train2014", 9)], tables(ent))
    assert m.tolist() == [-1] and r == ["no_noncrowd_instance"]


def test_column_map_requires_matching_names():
    assert DG.column_map(CATS, VOCAB) == {1: VOCAB.index("dog"), 2: VOCAB.index("cat"), 3: VOCAB.index("person"),
                                          5: VOCAB.index("car")}
    with pytest.raises(DG.DiagError):
        DG.column_map(CATS, VOCAB[:-1] + ["horse"])


def test_r64_is_fixed_on_gallery_with_category_id_ties():
    many = {i: f"c{i}" for i in range(1, 81)}
    cid2col = {i: i - 1 for i in many}
    g = np.asarray([i for i in range(1, 81) for _ in range(1 if i > 70 else 2)] + [-1])
    cell, table = DG.r64_map(g, cid2col)
    kept = sorted(c for c, v in cell.items() if v < 63)
    assert len(kept) == 63 and kept == list(range(1, 64))        # 1..70 have count 2 -> ties by id keep 1..63
    assert cell[64] == 63 and cell[80] == 63 and table[0] == {"category_id": 1, "count": 2, "cell": 0}


def test_u1_and_e1_by_brute_force():
    r = np.random.default_rng(0)
    eq = r.random((20, 30)) < .2
    sh = r.random((20, 30)) < .3
    j = r.random((20, 30)) < .8
    b = DG.pair_block(eq, sh, j)
    assert b["E1"] == pytest.approx((eq & sh & j).sum() / (sh & j).sum())
    assert b["U1"] == pytest.approx((eq & ~sh & j).sum() / (~sh & j).sum())
    assert b["U1_support"] == int((~sh & j).sum())


def test_d2_purity_denominator_is_all_eligible_gallery_rows():
    # code 4 holds 3 dogs (cid 1) + 1 car (cid 5); cars are outside the top-1 -> purity of code 4 for dog is 3/4
    g_main = np.asarray([1, 1, 1, 5, 1, 1, -1])
    g_code = np.asarray([4, 4, 4, 4, 9, 9, 4])          # the excluded row (-1) in code 4 is NOT counted
    out = DG.d2(g_main, g_code, CATS, top=1)
    c = out["categories"][0]
    assert c["category_id"] == 1 and c["n"] == 5
    assert {t["code"]: t["purity"] for t in c["top_codes"]} == {4: 0.75, 9: 1.0}
    assert c["weighted_purity"] == pytest.approx(3 / 5 * .75 + 2 / 5 * 1.0)
    assert c["k80"] == 2                                  # 3/5 < .8, 5/5 >= .8
    assert c["entropy_bits"] == pytest.approx(-(.6 * math.log2(.6) + .4 * math.log2(.4)))
    assert out["codeword_level"].startswith("NA") and out["raw_codon_level"].startswith("NA")


def test_d2_k80_ties_by_code_id_and_top10_ties_by_category_id():
    g_main = np.asarray([2, 2, 1, 1])
    g_code = np.asarray([7, 3, 5, 5])
    out = DG.d2(g_main, g_code, CATS, top=1)
    c = out["categories"][0]
    assert c["category_id"] == 1                          # count tie (2 vs 2) -> smaller category id
    out2 = DG.d2(np.asarray([2, 2]), np.asarray([7, 3]), CATS, top=1)
    assert [t["code"] for t in out2["categories"][0]["top_codes"]] == [3, 7]


def synth_population(nq=6, ng=12):
    paths = [path("train2014", i) for i in range(nq + ng)]
    lab = np.zeros((nq + ng, len(VOCAB)), np.int8)
    mains = [1, 2, 3, 5, 1, 2] + [1, 1, 2, 2, 3, 3, 5, 5, 1, 2, 3, 5]
    for i, c in enumerate(mains):
        lab[i, VOCAB.index(CATS[c])] = 1
    lab[0, VOCAB.index("person")] = 1                     # a multi-object query
    axes = {"O": {"M": lab.astype(bool), "vocab": VOCAB, "provisional": False}, "_paths": paths, "_labels": lab}
    ent = {("train2014", i): [ann(i, c, 10.0)] for i, c in enumerate(mains)}
    ent[("train2014", 11)] = []                           # gallery row 5 (index 11) has no instance -> excluded
    q, g = np.arange(nq), np.arange(nq, nq + ng)
    r = np.random.default_rng(3)
    z = {"q_rows": q, "g_rows": g, "q_paths": np.asarray([paths[i] for i in q]), "g_paths": np.asarray([paths[i] for i in g]),
         "q_labels": lab[q], "g_labels": lab[g], "q_slot": r.integers(0, 4, (nq, 5, 3)), "g_slot": r.integers(0, 4, (ng, 5, 3))}
    return axes, z, tables(ent), mains


def test_run_uses_one_eligibility_for_reference_and_current():
    axes, z, loader, mains = synth_population()
    out = DG.run(axes, z, loader)
    e = out["eligibility"]
    assert e["eligible_query"] == 6 and e["eligible_gallery"] == 11
    assert e["excluded_by_reason"]["gallery"] == {"ok": 11, "no_noncrowd_instance": 1}
    sup = {k: v["E1_support"] for k, v in out["D1_O_relevance"].items()}
    assert len(set(sup.values())) == 1                    # same eligible share pairs for all three codes
    q, g = np.arange(6), np.arange(6, 18)
    share = (axes["_labels"][q].astype(int) @ axes["_labels"][g].T.astype(int)) > 0
    share[:, 5] = False                                   # the excluded gallery row
    assert sup["CURRENT_s42_slot1_final_codon"] == int(share.sum())
    # R80 on single-object rows: every equal main object shares O -> precision 1
    assert out["D1_O_relevance"]["R80_main_object"]["precision"] == 1.0


def test_run_refuses_misaligned_labels():
    axes, z, loader, _ = synth_population()
    z["g_labels"] = z["g_labels"].copy()
    z["g_labels"][0, 0] ^= 1
    with pytest.raises(DG.DiagError):
        DG.run(axes, z, loader)


def test_run_refuses_population_errors():
    axes, z, loader, _ = synth_population()
    z["g_rows"] = z["g_rows"].copy()
    z["g_rows"][0] = z["q_rows"][0]
    with pytest.raises((SC.PopulationError, AssertionError, DG.DiagError)):
        DG.run(axes, z, loader)


def test_run_r64_counts_come_from_eligible_gallery_rows_only():
    axes, z, loader, mains = synth_population()
    out = DG.run(axes, z, loader)
    g_mains = [m for i, m in enumerate(mains[6:]) if i != 5]
    want = {c: g_mains.count(c) for c in set(g_mains)}
    assert {t["category_id"]: t["count"] for t in out["r64_table"]} == want


def test_d2_k80_counts_exactly_eighty_percent_as_covered():
    out = DG.d2(np.asarray([1, 1, 1, 1, 1]), np.asarray([4, 4, 4, 4, 9]), CATS, top=1)
    assert out["categories"][0]["k80"] == 1               # 4/5 = .8 exactly -> one code covers 80 %
