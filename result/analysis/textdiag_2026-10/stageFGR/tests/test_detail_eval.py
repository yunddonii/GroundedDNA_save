"""Synthetic checks of the FGR evaluator (no real data)."""
import json, os, sys
import numpy as np
import pytest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import fgr_core as C  # noqa: E402
import build_detail_eval_manifest as BM  # noqa: E402
import score_detail_retrieval as SD  # noqa: E402

ATOMS = [{"id": "obj:person", "kind": "object"}, {"id": "act:riding", "kind": "action", "needs_binding": True}]


def rec(image, atom, value, cond="C1", binding=None, **kw):
    r = {"image_id": image, "condition_id": cond, "atom_id": atom, "value": value, "evidence_source": "human_visual_judgement",
         "annotator": "t", "annotator_kind": "human", "adjudication": "single", "blind": True}
    if binding is not None:
        r["binding_ok"] = binding
    r.update(kw); return r


def test_and_rule():
    assert C.and_judgement(["yes", "yes"]) == "yes" and C.and_judgement(["yes", "no"]) == "no"
    assert C.and_judgement(["yes", "unknown"]) == "unknown" and C.and_judgement(["no", "unknown"]) == "no"


def test_actor_binding():
    at = ATOMS[1]
    assert C.atom_value({"act:riding": {"value": "yes", "binding_ok": None}}, at) == "unknown"
    assert C.atom_value({"act:riding": {"value": "yes", "binding_ok": False}}, at) == "no"
    assert C.atom_value({"act:riding": {"value": "yes", "binding_ok": True}}, at) == "yes"
    assert C.atom_value({}, at) == "unknown"          # not annotated -> unknown, never no


def _ann(vals):
    return {f"g{i}": {"obj:person": {"value": "yes"}, "act:riding": {"value": v, "binding_ok": True if v == "yes" else None}} for i, v in enumerate(vals)}


def test_unknown_bounds_fixed_denominator():
    g = [f"g{i}" for i in range(4)]; cond = {"atoms": ATOMS}
    e = C.e1_topk(np.arange(4), g, _ann(["yes", "unknown", "no", "yes"]), cond, 4)
    assert (e["yes"], e["no"], e["unknown"]) == (2, 1, 1) and e["lower"] == .5 and e["upper"] == .75 and e["coverage"] == .75


def test_tie_policy_model_independent_and_self_exclusion():
    gc = np.array([[0] * 15, [0] * 15, [1] + [0] * 14, [0] * 15]); perm = C.tie_permutation(4, 7)
    o1, d = C.hamming_rank(np.zeros(15, int), gc, perm); o2, _ = C.hamming_rank(np.zeros(15, int), gc.copy(), perm)
    assert (o1 == o2).all() and d[o1[-1]] == 1 and set(o1[:3]) == {0, 1, 3}
    o3, _ = C.hamming_rank(np.zeros(15, int), gc, perm, exclude=[0]); assert 0 not in o3 and len(o3) == 3


def test_expected_over_ties_needs_full_boundary_judgement():
    g = [f"g{i}" for i in range(4)]; cond = {"atoms": ATOMS}; dist = np.array([0, 1, 1, 1]); order = np.array([0, 1, 2, 3])
    ex = C.e1_expected_tie(dist, order, g, _ann(["yes", "yes", "no", "no"]), cond, 2)
    assert ex == pytest.approx((1 + 1 * (1 / 3)) / 2)                          # 1 above + 1 of 3 tied slots, 1/3 yes
    assert C.e1_expected_tie(dist, order, g, _ann(["yes", "yes", "unknown", "no"]), cond, 2) is None


def test_ap_restricted_denominator_and_na():
    g = [f"g{i}" for i in range(5)]; cond = {"atoms": ATOMS}; order = np.arange(5)
    restrict = np.array([True, False, True, True, False])
    a = _ann(["no", "yes", "yes", "no", "yes"])                                    # unrestricted yes items must not count
    assert C.ap_restricted(order, g, a, cond, restrict) == pytest.approx(0.5)       # restricted order g0(no) g2(yes) g3(no)
    a2 = {k: v for k, v in a.items() if k != "g3"}                                 # only a top-K union judged -> NA, no AP
    assert C.ap_restricted(order, g, a2, cond, restrict) is None


def test_paired_bootstrap_alignment_and_clusters():
    r = C.paired_bootstrap([.5, None, .7, .9], [.4, .3, None, .6], ["q1", "q1", "q2", "q3"], B=200)
    assert r["n_rows"] == 2 and r["n_clusters"] == 2 and r["mean"] == pytest.approx(.2)


def test_annotation_validation_refuses_training_text():
    conds = {"C1": {"atoms": ATOMS}}
    assert C.validate_annotations([rec("a", "obj:person", "yes")], conds)["C1"]["a"]["obj:person"]["value"] == "yes"
    for bad in (dict(evidence_source="vlm_training_caption"), dict(evidence_source="anything"), dict(atom_id="act:flying"), dict(blind=False)):
        with pytest.raises(ValueError):
            C.validate_annotations([dict(rec("a", "obj:person", "yes"), **bad)], conds)
    with pytest.raises(ValueError):                                                  # a caption mention never judges an action
        C.validate_annotations([rec("a", "act:riding", "yes", evidence_source="coco_human_captions_mention")], conds, "mention_proxy")


def test_truth_mode_caption_mention():
    conds = {"C1": {"atoms": ATOMS}}; r = rec("a", "obj:person", "yes", evidence_source="coco_human_captions_mention")
    with pytest.raises(ValueError, match="not truth in mode visual_detail"):          # primary mode: no text-only truth for ANY atom
        C.validate_annotations([r], conds)
    assert C.validate_annotations([r], conds, "mention_proxy")["C1"]["a"]["obj:person"]["evidence_class"] == "caption_mention"


def test_spec_codes_bound_to_manifest(tmp_path):
    man, recs, _ = _setup(tmp_path, GOOD, GOOD[::-1].copy())                         # M and B must differ in bytes
    spec = json.load(open(man["spec"])); spec["models"]["M"]["codes"] = str(tmp_path / "b.npz")     # spec says A, manifest says B
    (tmp_path / "spec.json").write_text(json.dumps(spec)); man["spec_sha256"] = C.sha256_file(tmp_path / "spec.json")
    with pytest.raises(ValueError, match="spec codes path"):
        C.load_inputs(man)
    spec["models"]["M"] = {"codes_sha256": man["models"]["B"]["sha256"]}
    (tmp_path / "spec.json").write_text(json.dumps(spec)); man["spec_sha256"] = C.sha256_file(tmp_path / "spec.json")
    with pytest.raises(ValueError, match="codes_sha256"):
        C.load_inputs(man)
    spec["models"]["M"] = {"codes_sha256": man["models"]["M"]["sha256"], "epoch": 44}
    (tmp_path / "m.json").write_text(json.dumps({"epoch": 39}))
    (tmp_path / "spec.json").write_text(json.dumps(spec)); man["spec_sha256"] = C.sha256_file(tmp_path / "spec.json")
    with pytest.raises(ValueError, match="extraction sidecar"):
        C.load_inputs(man)
    (tmp_path / "m.json").write_text(json.dumps({"epoch": 44})); spec["models"]["M"]["seed"] = 42
    (tmp_path / "spec.json").write_text(json.dumps(spec)); man["spec_sha256"] = C.sha256_file(tmp_path / "spec.json")
    st = C.load_inputs(man)[0]["_provenance_status"]["M"]
    assert st["epoch"].startswith("verified") and st["seed"].startswith("declared only")


def test_counterexample_disputed_is_not_yes():
    conds = {"C1": {"atoms": ATOMS}}
    a = C.validate_annotations([rec("a", "obj:person", "yes", adjudication="disputed")], conds)
    assert a["C1"]["a"]["obj:person"]["value"] == "unknown"


def test_counterexample_duplicate_refused():
    conds = {"C1": {"atoms": ATOMS}}
    for order in ((rec("a", "obj:person", "yes"), rec("a", "obj:person", "no")), (rec("a", "obj:person", "no"), rec("a", "obj:person", "yes"))):
        with pytest.raises(ValueError, match="duplicate"):
            C.validate_annotations(list(order), conds)


def _npz(p, q, g, qd, gd, ql=None, gl=None):
    ql = np.ones((len(q), 2), np.int8) if ql is None else ql; gl = np.ones((len(g), 2), np.int8) if gl is None else gl
    np.savez(p, q_paths=np.array(["/x/images/" + s for s in q]), g_paths=np.array(["/x/images/" + s for s in g]), q_dna=qd, g_dna=gd, q_labels=ql, g_labels=gl)


def test_manifest_checks(tmp_path):
    spec = tmp_path / "spec.json"; spec.write_text(json.dumps({"query_ids_sha256": "<x>", "gallery_ids_sha256": "<x>"}))
    train = ["images/q1", "images/g1", "images/g2"]; z = np.zeros((1, 15), np.int8); zg = np.zeros((2, 15), np.int8)
    _npz(tmp_path / "a.npz", ["q1"], ["g1", "g2"], z, zg); _npz(tmp_path / "b.npz", ["q1"], ["g2", "g1"], z, zg)
    m = BM.build(str(spec), {"A": str(tmp_path / "a.npz")}, train); assert m["n_gallery"] == 2
    with pytest.raises(ValueError, match="order"):
        BM.build(str(spec), {"A": str(tmp_path / "a.npz"), "B": str(tmp_path / "b.npz")}, train)
    _npz(tmp_path / "c.npz", ["g1"], ["g1", "g2"], z, zg)
    with pytest.raises(ValueError, match="self pair"):
        BM.build(str(spec), {"C": str(tmp_path / "c.npz")}, train)
    _npz(tmp_path / "d.npz", ["q1"], ["g1", "zz"], z, zg)
    with pytest.raises(ValueError, match="outside the train split"):
        BM.build(str(spec), {"D": str(tmp_path / "d.npz")}, train)


def _setup(tmp_path, gd_m, gd_b, e2=None, K=2, tie="fixed model-independent permutation", models=("M", "B")):
    q = ["q1"]; g = [f"g{i}" for i in range(4)]; qd = np.zeros((1, 15), np.int8)
    _npz(tmp_path / "m.npz", q, g, qd, gd_m); _npz(tmp_path / "b.npz", q, g, qd, gd_b)
    spec = {"conditions": {"C1": {"query_image": "q1", "atoms": ATOMS, "target_label_index": 0}}, "K": K, "tie_policy": {"kind": tie, "seed": 1},
            "models": {m: {"codes": str(tmp_path / ("m.npz" if m == "M" else "b.npz"))} for m in models}, "E2": e2 or {"mode": "fixed_id_list", "ids": {"C1": g}}}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    man = {"spec": str(tmp_path / "spec.json"), "spec_sha256": C.sha256_file(tmp_path / "spec.json"),
           "models": {"M": {"codes": str(tmp_path / "m.npz"), "sha256": C.sha256_file(tmp_path / "m.npz")},
                      "B": {"codes": str(tmp_path / "b.npz"), "sha256": C.sha256_file(tmp_path / "b.npz")}}}
    recs = []
    for gi, v in zip(g, ["yes", "yes", "no", "no"]):
        recs += [rec(gi, "obj:person", "yes"), rec(gi, "act:riding", v, binding=True)]
    return man, recs, g


GOOD = np.array([[0] * 15, [0] * 15, [1] * 15, [1] * 15], np.int8)


def test_score_end_to_end_paired(tmp_path):
    man, recs, _ = _setup(tmp_path, GOOD, GOOD[::-1].copy())
    r = SD.score(man, recs, baseline="B")
    assert r["models"]["M"]["rows"][0]["lower"] == 1.0 and r["models"]["B"]["rows"][0]["lower"] == 0.0
    p = r["paired"]["M-B"]
    assert p["lower_minus_lower (difference of the lower bounds; NOT a bound of the true difference)"]["mean"] == pytest.approx(1.0)
    assert p["conservative_range_given_unknowns"]["lo (lower_A - upper_B)"] == pytest.approx(1.0)
    assert r["models"]["M"]["rows"][0]["E2_ap"] == pytest.approx(1.0) and r["models"]["M"]["rows"][0]["evidence_classes_topK"] == {"human_visual": 4}


def test_counterexample_changed_code_refused(tmp_path):
    man, recs, _ = _setup(tmp_path, GOOD, GOOD[::-1].copy())
    _npz(tmp_path / "m.npz", ["q1"], [f"g{i}" for i in range(4)], np.zeros((1, 15), np.int8), GOOD[::-1].copy())   # swapped after freezing
    with pytest.raises(ValueError, match="changed"):
        SD.score(man, recs, baseline="B")


def test_inputs_contract_refusals(tmp_path):
    with pytest.raises(ValueError, match="K"):
        man, recs, _ = _setup(tmp_path, GOOD, GOOD, K=5); SD.score(man, recs)
    with pytest.raises(ValueError, match="tie policy"):
        man, recs, _ = _setup(tmp_path, GOOD, GOOD, tie="best first"); SD.score(man, recs)
    with pytest.raises(ValueError, match="spec.models"):
        man, recs, _ = _setup(tmp_path, GOOD, GOOD, models=("M",)); SD.score(man, recs)
    with pytest.raises(ValueError, match="E2 mode"):
        man, recs, _ = _setup(tmp_path, GOOD, GOOD, e2={"mode": "model_labels"}); SD.score(man, recs)


def test_e2_shared_reference(tmp_path):
    g = [f"g{i}" for i in range(4)]
    np.savez(tmp_path / "ref.npz", q_paths=np.array(["/x/images/q1"]), g_paths=np.array(["/x/images/" + x for x in g]),
             q_labels=np.array([[1, 0]], np.int8), g_labels=np.array([[1, 0], [0, 1], [1, 0], [0, 1]], np.int8))
    e2 = {"mode": "reference_labels_target", "reference_labels": str(tmp_path / "ref.npz"), "reference_labels_sha256": C.sha256_file(tmp_path / "ref.npz")}
    man, recs, _ = _setup(tmp_path, GOOD, GOOD[::-1].copy(), e2=e2)
    spec, codes, restrict = C.load_inputs(man)
    assert restrict["C1"].tolist() == [True, False, True, False]                     # one restricted gallery, shared by M and B
    r = SD.score(man, recs, baseline="B"); assert all(x["rows"][0]["E2_restricted_n"] == 2 for x in r["models"].values())
    np.savez(tmp_path / "ref2.npz", q_paths=np.array(["/x/images/q1"]), g_paths=np.array(["/x/images/" + x for x in g[::-1]]),
             q_labels=np.array([[1, 0]], np.int8), g_labels=np.zeros((4, 2), np.int8))
    e2b = {"mode": "reference_labels_any_shared", "reference_labels": str(tmp_path / "ref2.npz"), "reference_labels_sha256": C.sha256_file(tmp_path / "ref2.npz")}
    man, recs, _ = _setup(tmp_path, GOOD, GOOD, e2=e2b)
    with pytest.raises(ValueError, match="not aligned"):
        C.load_inputs(man)
