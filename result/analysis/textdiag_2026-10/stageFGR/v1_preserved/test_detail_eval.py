"""Synthetic checks of the FGR evaluator (no real data)."""
import json, os, sys
import numpy as np
import pytest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import fgr_core as C  # noqa: E402
import build_detail_eval_manifest as BM  # noqa: E402
import score_detail_retrieval as SD  # noqa: E402

ATOMS = [{"id": "obj:person", "kind": "object"}, {"id": "act:riding", "kind": "action", "needs_binding": True}]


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
    rec = {"image_id": "a", "condition_id": "C1", "atom_id": "obj:person", "value": "yes", "evidence_source": "human_visual_judgement", "annotator": "x", "adjudication": "single"}
    assert C.validate_annotations([rec], conds)["C1"]["a"]["obj:person"]["value"] == "yes"
    with pytest.raises(ValueError):
        C.validate_annotations([dict(rec, evidence_source="vlm_training_caption")], conds)
    with pytest.raises(ValueError):
        C.validate_annotations([dict(rec, atom_id="act:flying")], conds)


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


def test_score_end_to_end_paired(tmp_path):
    q = ["q1"]; g = [f"g{i}" for i in range(4)]
    qd = np.zeros((1, 15), np.int8); good = np.array([[0] * 15, [0] * 15, [1] * 15, [1] * 15], np.int8); bad = good[::-1].copy()
    _npz(tmp_path / "m.npz", q, g, qd, good); _npz(tmp_path / "b.npz", q, g, qd, bad)
    spec = {"conditions": {"C1": {"query_image": "q1", "atoms": ATOMS}}, "K": 2, "tie_policy": {"seed": 1}}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    man = {"spec": str(tmp_path / "spec.json"), "models": {"M": {"codes": str(tmp_path / "m.npz")}, "B": {"codes": str(tmp_path / "b.npz")}}}
    recs = []
    for gi, v in zip(g, ["yes", "yes", "no", "no"]):
        recs += [{"image_id": gi, "condition_id": "C1", "atom_id": "obj:person", "value": "yes", "evidence_source": "human_visual_judgement", "annotator": "t", "adjudication": "single"},
                 {"image_id": gi, "condition_id": "C1", "atom_id": "act:riding", "value": v, "binding_ok": True, "evidence_source": "human_visual_judgement", "annotator": "t", "adjudication": "single"}]
    r = SD.score(man, recs, baseline="B")
    assert r["models"]["M"]["rows"][0]["lower"] == 1.0 and r["models"]["B"]["rows"][0]["lower"] == 0.0
    assert r["paired"]["M-B"]["lower"]["mean"] == pytest.approx(1.0) and r["models"]["M"]["rows"][0]["E2_ap"] == pytest.approx(1.0)
