"""(2026-12-03) rot_table: input contracts and row labels on synthetic records (no stored official value is read)."""
import json, os, sys
import pytest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import rot_table as T  # noqa: E402
P = {"mscoco": 44, "nuswide": 9, "flickr25k": 9}


def row(seed, v=.5, x=True, d=None):
    r = {"seed": seed, "status": "ok", "mAP_at_R": v + seed / 1e4, "db_U_over_N": .3, "db_pair_collision": .001, "code_len": 15}
    if x:
        r["crosscheck"] = {"ok": True}
    if d:
        r["dir"] = d
    return r


def stored():
    return {"status": "complete", "floor": {"judged": True}, "R": 5000, "policy": "global_first (gf_batch_project_to_valid)", "canonical_rule": "basename",
            "ours_on": [row(s, .6) for s in (42, 43, 44)], "baselines": {m: [row(s, .4 + i / 100, False) for s in (42, 43, 44)] for i, m in enumerate(T.METHODS)}}


def cpdt(k):
    return {"R": 5000, "policy": "global_first (gf_batch_project_to_valid)", "canonical_rule": "basename", "ours_on": [row(s, .61) for s in (42, 43, 44)],
            "ours_off": [] if k == "mscoco" else [row(s, .6) for s in (42, 43, 44)], "baselines": {}}


def ro(k):
    on = [row(42, .62, d=f"/o/codes/{k}/RUN_s42+bs__e{P[k]:03d}"), row(42, .63, d=f"/o/codes/{k}/RUN_s42+bs__e059")]
    return {"R": 5000, "policy": "global_first (gf_batch_project_to_valid)", "canonical_rule": "basename", "ours_on": on,
            "ours_off": [] if k == "mscoco" else [row(s, .6) for s in (42, 43, 44)], "baselines": {}}


def sr(short):
    axes = T.A_AXES[short]; own = T.OWN[short]
    mods = ["RO_P", "RO_L", "CPD_s42_P", "CPD_s43_P", "CPD_s44_P"] + ([] if short == "coco" else ["CURRENT_s42_P", "CURRENT_s43_P", "CURRENT_s44_P"])
    st = {"coco": {"O": "valid", "O-p": "sensitivity", "A": "valid", "L": "valid"}, "nus": {"object": "valid", "scene": "valid", "ambiguous": "report only"},
          "flickr": {a: "not established (provisional)" for a in axes}}[short]
    m = {n: {"A": {**{a: {"ap": .3, "ap_n": 10, "ap_chance": .1, "p10": .2, "p100": .2} for a in axes},
                   "graded": {"ndcg10": .5, "ndcg100": .5, "ndcg1000": .5, "ndcg10_chance": .2}},
             "pairs": {p: {"precision": .5, "E1": .1, "U1": .01, "lift": 2.0, "counts": {}} for p in own}, "status": "scored"} for n in mods}
    return {"population": {"kind": "official", "n_query": 5, "n_gallery": 50}, "coverage_rows": {}, "axis_status": st, "models": m}


def cs():
    mods = ["RO_P", "RO_L", "CPD_s42_P", "CPD_s43_P", "CPD_s44_P"]
    return {"models": {n: {"s@10": .4, "s@10-s_rand": .2, "status": "scored"} for n in mods}, "established": True, "coverage": {"query_rows_0_captions": 0, "gallery_rows_0_captions": 0},
            "G3": {"pass": True}, "oracle": {"s@10": .7}}


def setup(tmp_path, monkeypatch, mut=None):
    for d in ("compare", "stored", "cpdt", "interp"):
        (tmp_path / d).mkdir()
    for k, s in (("mscoco", "coco"), ("nuswide", "nus"), ("flickr25k", "flickr")):
        recs = {"stored": stored(), "cpdt": cpdt(k), "ro": ro(k), "sr": sr(s)}
        if mut and mut[0] in recs and mut[1] == k:
            mut[2](recs[mut[0]])
        (tmp_path / "stored" / f"terminal_compare_{s}.json").write_text(json.dumps(recs["stored"]))
        (tmp_path / "cpdt" / f"compare_{k}.json").write_text(json.dumps(recs["cpdt"]))
        (tmp_path / "compare" / f"compare_{k}.json").write_text(json.dumps(recs["ro"]))
        (tmp_path / "interp" / f"sr_{s}.json").write_text(json.dumps(recs["sr"]))
    c = cs()
    if mut and mut[0] == "cs":
        mut[2](c)
    (tmp_path / "interp" / "cs_coco.json").write_text(json.dumps(c))
    monkeypatch.setattr(T, "OFF", str(tmp_path)); monkeypatch.setattr(T, "STORED_DIR", str(tmp_path / "stored")); monkeypatch.setattr(T, "CPDT_DIR", str(tmp_path / "cpdt"))


def test_table_pass_and_labels(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch); assert T.main() == 0
    b = json.load(open(tmp_path / "ROT_TABLE_B.json")); md = open(tmp_path / "ROT_TABLE_B.md").read(); mc = open(tmp_path / "ROT_TABLE_C.md").read()
    d = b["datasets"]["nuswide"]
    assert d["ro"]["P"]["endpoint"] == "e009" and d["ro"]["L"]["endpoint"] == "e059" and d["cpd"]["endpoint"] == "e009" and d["current"]["endpoint"] == "e009"
    assert abs(d["differences_seed42"]["RO_L - CPD_P (crosses endpoints; training-length difference)"] - (.63 - .61)) < 1e-12
    lim = " ".join(T.LIMITS_B)
    for txt in ("crosses endpoints", "training-length difference", "NOT an isolated RO effect", "not a fresh held-out confirmation", "Reported model",
                "One metric only", "intervention evidence"):
        assert txt in lim, txt                                     # the fixed limit statements themselves
    assert all(x in md for x in T.LIMITS_B) and all(x in mc for x in T.LIMITS_C)
    assert "not established" in " ".join(T.LIMITS_C) and "not semantic equivalence" in " ".join(T.LIMITS_C)
    for txt in ("SAME seed-42 refit", "never averaged", "+1 percentage point", "not +1 %", "seed-42-matched differences are shown separately"):
        assert txt in lim, txt                                     # (post-review 4) reporting contract, table B
    limc = " ".join(T.LIMITS_C)
    for txt in ("does not show direct natural-language decoding, role binding or causal faithfulness", "query + gallery rows combined",
                "reported separately", "does not establish >= 99 % query coverage", "one seed (42)", "not a fresh held-out confirmation"):
        assert txt in limc, txt                                    # (post-review 4) reporting contract, table C
    assert "pp)" in md and "Seed-42-matched differences" in md
    cc = json.load(open(tmp_path / "ROT_TABLE_C.json"))["datasets"]["mscoco"]["cs"]
    assert cc["query_excluded"] == 0 and cc["gallery_excluded_rate"] == 0.0 and "query 0 / 5 (0.0000%)" in mc
    assert "mAP_at_R" in json.dumps(b) and "raw_mAP" not in json.dumps(b) and "ndcg" not in json.dumps(b)
    assert "not established (provisional)" in mc and "CURRENT (official codes on /data: EIO)" in mc and "9 baselines (official codes unreadable: EIO)" in mc
    assert "s@10" in mc and "mAP_at_R" not in open(tmp_path / "ROT_TABLE_C.json").read()


RO_MUT = [lambda r: r["ours_on"].append(row(42, .6, d="/x__e044")), lambda r: r["ours_on"][0].__setitem__("seed", 43), lambda r: r["ours_on"].reverse(),
          lambda r: r["ours_on"][1]["crosscheck"].__setitem__("ok", False), lambda r: r["ours_on"][0].__setitem__("code_len", 14),
          lambda r: r.__setitem__("baselines", {"oh": []}), lambda r: r["ours_off"][0].__setitem__("mAP_at_R", r["ours_off"][0]["mAP_at_R"] + 2e-6),
          lambda r: r.__setitem__("R", 1000), lambda r: r["ours_on"][1].__setitem__("status", "UNESTABLISHED: x"), lambda r: r.__setitem__("ours_off", [])]


@pytest.mark.parametrize("i", range(len(RO_MUT)))
def test_ro_contract_negative(tmp_path, monkeypatch, i):
    setup(tmp_path, monkeypatch, ("ro", "nuswide", RO_MUT[i]))
    with pytest.raises((AssertionError, KeyError)):
        T.main()
    assert not (tmp_path / "ROT_TABLE_B.json").exists() and not (tmp_path / "ROT_TABLE_C.json").exists()


@pytest.mark.parametrize("mut", [("cpdt", "flickr25k", lambda r: r["ours_on"].pop()), ("cpdt", "mscoco", lambda r: r.__setitem__("ours_off", [row(s) for s in (42, 43, 44)])),
                                 ("stored", "nuswide", lambda r: r["baselines"].pop("oh")), ("stored", "mscoco", lambda r: r.__setitem__("status", "incomplete")),
                                 ("ro", "mscoco", lambda r: r.__setitem__("ours_off", [row(s, .6) for s in (42, 43, 44)])),
                                 ("sr", "nuswide", lambda r: r["population"].__setitem__("kind", "validation")),
                                 ("cs", None, lambda c: c["models"].pop("RO_L"))])
def test_other_contracts_negative(tmp_path, monkeypatch, mut):
    setup(tmp_path, monkeypatch, mut)
    with pytest.raises((AssertionError, KeyError)):
        T.main()
    assert not (tmp_path / "ROT_TABLE_B.json").exists()


def test_unavailable_reference_row(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, ("sr", "nuswide", lambda r: r["models"]["CURRENT_s44_P"].__setitem__("status", "unavailable") or r["models"]["CURRENT_s44_P"].__setitem__("reason", "PopulationError: order")))
    assert T.main() == 0
    c = json.load(open(tmp_path / "ROT_TABLE_C.json"))["datasets"]["nuswide"]["models"]["CURRENT_s44_P"]
    assert c["status"] == "unavailable" and "unavailable: PopulationError: order" in open(tmp_path / "ROT_TABLE_C.md").read()


def test_cs_exclusion_rates_reported_per_side(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, ("cs", None, lambda c: c["coverage"].update({"query_rows_0_captions": 1, "gallery_rows_0_captions": 2})))
    assert T.main() == 0
    cc = json.load(open(tmp_path / "ROT_TABLE_C.json"))["datasets"]["mscoco"]["cs"]
    assert (cc["query_excluded"], cc["gallery_excluded"]) == (1, 2) and cc["query_excluded_rate"] == 1 / 5 and cc["gallery_excluded_rate"] == 2 / 50
    assert cc["combined_excluded_rate"] == 3 / 55
    mc = open(tmp_path / "ROT_TABLE_C.md").read()
    assert "query 1 / 5 (20.0000%)" in mc and "gallery 2 / 50 (4.0000%)" in mc and "combined 5.4545%" in mc
