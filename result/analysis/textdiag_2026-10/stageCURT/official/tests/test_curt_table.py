"""(2026-12-03) curt_table tests on SYNTHETIC inputs (no official value): contracts refuse malformed inputs before anything is written; table B
carries the value reproduction outcome and labels a NOT REPRODUCED seed 'refit repeat, not the 11-05 model'; table C shows the stored ROT
reference rows only when the control passed; the reporting-contract phrases are present."""
import copy, json, os, sys
import pytest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import curt_table as TB  # noqa: E402
import test_curt_verify as TV  # noqa: E402
V = TB.V
METHODS = TB.METHODS


def row(d, s, v, xcheck=True):
    r = {"dir": d, "seed": s, "status": "ok", "mAP_at_R": v, "db_N": 9, "db_U_over_N": .2, "db_pair_collision": .001, "code_len": 15}
    if xcheck:
        r["crosscheck"] = {"ok": True}
    return r


def stored():
    return {"R": 5000, "policy": "global_first (x)", "canonical_rule": "basename", "status": "complete", "floor": {"judged": True},
            "ours_on": [row(f"/s/on_s{s}", s, .78) for s in (42, 43, 44)], "ours_off": [],
            "baselines": {m: [row(f"/b/{m}{s}", s, .5 + i / 100, False) for s in (42, 43, 44)] for i, m in enumerate(METHODS)}}


def cpdt():
    return {"R": 5000, "policy": "global_first (x)", "canonical_rule": "basename", "ours_on": [row(f"/c/cpd_s{s}+bs__e044", s, .79) for s in (42, 43, 44)],
            "ours_off": [], "baselines": {}}


def rot():
    return {"R": 5000, "policy": "global_first (x)", "canonical_rule": "basename", "ours_on": [row("/r/ro_s42+bs__e044", 42, .8), row("/r/ro_s42+bs__e059", 42, .81)],
            "ours_off": [], "baselines": {}}


def new():
    return {"R": 5000, "policy": "global_first (x)", "canonical_rule": "basename", "ours_on": [row(f"/o/codes/mscoco/{TV.code_name(s)}", s, .78) for s in (42, 43, 44)],
            "ours_off": [], "baselines": {}}


def repro(not_s=None):
    seeds = {}
    for s in (42, 43, 44):
        ok = s != not_s
        rec = {"n_fields": 5, "n_equal": 5 if ok else 4, "missing_in_new": [], "differ": [] if ok else [{"field": "bio_mAP_at_R"}], "extra_in_new": [], "reproduced": ok}
        seeds[str(s)] = {"status": "REPRODUCED" if ok else "NOT REPRODUCED", "label": V.LABEL_OK if ok else V.LABEL_NOT, "gf_record": rec,
                         "compare_row": {"n_fields": 3, "n_equal": 3, "missing_in_new": [], "differ": [], "extra_in_new": [], "reproduced": True}}
    return {"complete": True, "rule": V.RULE, "seeds": seeds}


A = {"ap": .5, "ap_n": 10, "ap_chance": .1, "p10": .4, "p100": .3}


def sr_model(v=.5):
    return {"status": "scored", "A": {**{a: {**A, "ap": v} for a in TB.AXES}, "graded": {"ndcg10": .6, "ndcg100": .5, "ndcg1000": .4, "ndcg10_chance": .1}},
            "pairs": {p: {"precision": .3, "E1": .2, "U1": .1, "lift": 2.0, "counts": {"S": 1}} for p in TB.OWN}}


def cs_model(v=.4):
    return {"status": "scored", "s@10": v, "s@10-s_rand": v - .1}


def setup(tmp, monkeypatch, not_s=None, ref_pass=True, mutate=None):
    off = tmp / "off"; monkeypatch.setattr(TB, "OFF", str(off))
    files = {"STORED_CMP": stored(), "CPDT_COMPARE": cpdt(), "ROT_COMPARE": rot()}
    rot_sr = {"population": {"kind": "official", "n_query": 5000, "n_gallery": 107218}, "models": {n: sr_model(.4) for n in TB.REF_ROWS}}
    rot_cs = {"models": {n: cs_model(.3) for n in TB.REF_ROWS}}
    ins = {"compare/compare_mscoco.json": new(), "repro/value_reproduction.json": repro(not_s),
           "interp_ok.json": {"pass": True, "reference_control": {"pass": ref_pass, "sr_row": ref_pass}},
           "interp/sr_coco.json": {"population": {"kind": "official", "n_query": 5000, "n_gallery": 107218}, "coverage_rows": {}, "axis_status": {"O": "valid"},
                                   "models": {f"CURRENT_s{s}": sr_model() for s in (42, 43, 44)}},
           "interp/cs_coco.json": {"population": {"kind": "official"}, "coverage": {"query_rows_0_captions": 0, "gallery_rows_0_captions": 0},
                                   "G3": {"pass": True}, "established": True, "oracle": {"s@10": .9, "s@10-s_rand": .8}, "emb": {"sha256": "e"},
                                   "models": {f"CURRENT_s{s}": cs_model() for s in (42, 43, 44)}}}
    if mutate:
        mutate(files, ins, rot_sr, rot_cs)
    for k, v in files.items():
        monkeypatch.setattr(TB, k, TV.write_json(str(tmp / f"{k}.json"), v))
    monkeypatch.setattr(TB, "ROT_SR", TV.write_json(str(tmp / "rot_sr.json"), rot_sr)); monkeypatch.setattr(TB, "ROT_CS", TV.write_json(str(tmp / "rot_cs.json"), rot_cs))
    for k, v in ins.items():
        TV.write_json(str(off / k), v)
    return off


def test_tables_all_reproduced(tmp_path, monkeypatch):
    off = setup(tmp_path, monkeypatch); assert TB.main() == 0
    b = json.load(open(off / "CURT_TABLE_B.json")); md = open(off / "CURT_TABLE_B.md").read()
    rr = md.split("## MS-COCO")[1].split("\n")[4]
    assert b["value_reproduction"]["n_reproduced"] == 3 and "3 of 3 seeds reproduced" in md and rr.count("0.7800 [R]") == 3 and " [N] |" not in rr
    c = json.load(open(off / "CURT_TABLE_C.json"))
    assert c["reference_rows_shown"] is True and sorted(n for n in c["models"] if n.startswith("REF_")) == sorted("REF_" + n for n in TB.REF_ROWS)
    assert c["models"]["CURRENT_s42"]["value_reproduction"] == "REPRODUCED"


def test_tables_not_reproduced_seed_labelled(tmp_path, monkeypatch):
    off = setup(tmp_path, monkeypatch, not_s=43); assert TB.main() == 0
    md = open(off / "CURT_TABLE_B.md").read(); b = json.load(open(off / "CURT_TABLE_B.json"))
    assert b["current_refit_repeat"]["label"]["43"] == V.LABEL_NOT and "| 43 | NOT REPRODUCED | refit repeat, not the 11-05 model |" in md
    assert "0.7800 [N]" in md and b["value_reproduction"]["n_reproduced"] == 2
    c = json.load(open(off / "CURT_TABLE_C.json")); cmd = open(off / "CURT_TABLE_C.md").read()
    assert c["models"]["CURRENT_s43"]["label"] == V.LABEL_NOT and "CURRENT s43 refit repeat [N]" in cmd


def test_table_c_withholds_reference_rows_when_control_fails(tmp_path, monkeypatch):
    off = setup(tmp_path, monkeypatch, ref_pass=False); assert TB.main() == 0
    c = json.load(open(off / "CURT_TABLE_C.json"))
    assert c["reference_rows_shown"] is False and not any(n.startswith("REF_") for n in c["models"]) and "Reference rows withheld" in open(off / "CURT_TABLE_C.md").read()


@pytest.mark.parametrize("mut", [
    lambda f, i, rs, rc: i["compare/compare_mscoco.json"]["ours_on"].pop(),
    lambda f, i, rs, rc: i["compare/compare_mscoco.json"].__setitem__("ours_off", [row("/x", 42, .1)]),
    lambda f, i, rs, rc: i["compare/compare_mscoco.json"]["ours_on"][0].__setitem__("dir", "/o/other__e059"),
    lambda f, i, rs, rc: i["compare/compare_mscoco.json"]["ours_on"][1]["crosscheck"].__setitem__("ok", False),
    lambda f, i, rs, rc: i["repro/value_reproduction.json"]["seeds"]["42"].__setitem__("label", V.LABEL_OK) or i["repro/value_reproduction.json"]["seeds"]["42"].__setitem__("status", "NOT REPRODUCED"),
    lambda f, i, rs, rc: i["repro/value_reproduction.json"].__setitem__("rule", {"precision": "1e-6"}),
    lambda f, i, rs, rc: f["STORED_CMP"]["baselines"].pop("oh"),
    lambda f, i, rs, rc: f["ROT_COMPARE"]["ours_on"].reverse(),
    lambda f, i, rs, rc: i["interp_ok.json"].__setitem__("pass", False),
    lambda f, i, rs, rc: rs["population"].__setitem__("n_gallery", 7),
])
def test_contracts_refuse_before_writing(tmp_path, monkeypatch, mut):
    off = setup(tmp_path, monkeypatch, mutate=mut)
    with pytest.raises((AssertionError, KeyError)):
        TB.main()
    assert not any((off / f"CURT_TABLE_{x}.{e}").exists() for x in "BC" for e in ("json", "md"))


def test_reporting_contract_phrases():
    b, c = " ".join(TB.LIMITS_B), " ".join(TB.LIMITS_C)
    for p in ("HISTORICAL COMPARISON only", "not a training target", "not an endpoint selector", "not a retry criterion", "do not prove identical codes or weights",
              "refit repeat, not the 11-05 model", "+1 percentage point", "not a fresh held-out confirmation", "no statistical hypothesis test"):
        assert p in b, p
    for p in ("does not establish >= 99 % query coverage", "not semantic equivalence", "A higher U1 is not an improvement", "refit repeat, not the 11-05 model",
              "control re-score"):
        assert p in c, p
