"""(2026-11-30) cpdt_table input-contract tests on synthetic records (no stored official values)."""
import json, os, sys
import pytest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import cpdt_table as T  # noqa: E402


def row(seed, v=.5, x=True):
    r = {"seed": seed, "status": "ok", "mAP_at_R": v + seed / 1e4, "db_U_over_N": .3, "db_pair_collision": .001, "code_len": 15}
    if x:
        r["crosscheck"] = {"ok": True}
    return r


def stored():
    return {"status": "complete", "floor": {"judged": True}, "R": 5000, "policy": "global_first (gf_batch_project_to_valid)", "canonical_rule": "basename",
            "ours_on": [row(s, .6) for s in (42, 43, 44)], "baselines": {m: [row(s, .4 + i / 100, False) for s in (42, 43, 44)] for i, m in enumerate(T.METHODS)}}


def cpd(k):
    on = [row(s, .61) for s in (42, 43, 44)]
    return {"R": 5000, "policy": "global_first (gf_batch_project_to_valid)", "canonical_rule": "basename", "ours_on": on,
            "ours_off": [] if k == "mscoco" else [row(s, .6) for s in (42, 43, 44)], "baselines": {}}


def setup(tmp_path, monkeypatch, mut_stored=None, mut_cpd=None):
    (tmp_path / "compare").mkdir(); (tmp_path / "stored").mkdir()
    for k, s in (("mscoco", "coco"), ("nuswide", "nus"), ("flickr25k", "flickr")):
        a, b = stored(), cpd(k)
        if mut_stored and mut_stored[0] == k:
            mut_stored[1](a)
        if mut_cpd and mut_cpd[0] == k:
            mut_cpd[1](b)
        (tmp_path / "stored" / f"terminal_compare_{s}.json").write_text(json.dumps(a)); (tmp_path / "compare" / f"compare_{k}.json").write_text(json.dumps(b))
    monkeypatch.setattr(T, "OFF", str(tmp_path)); monkeypatch.setattr(T, "STORED_DIR", str(tmp_path / "stored"))


def test_table_pass(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch); assert T.main() == 0
    d = json.load(open(tmp_path / "CPDT_TABLE.json"))["datasets"]["nuswide"]; assert abs(d["cpd_minus_current_mean"] - .01) < 1e-12


STORED_MUT = [lambda a: a["baselines"]["oh"].__setitem__(1, row(42, .4, False)), lambda a: a["baselines"].pop("hhch"),
              lambda a: a.__setitem__("R", 4999), lambda a: a.__setitem__("policy", "dp_base_hamming_v1"), lambda a: a["ours_on"].pop(),
              lambda a: a["ours_on"][0]["crosscheck"].__setitem__("ok", False), lambda a: a.__setitem__("status", "incomplete"),
              lambda a: a["baselines"]["cimon"][2].__setitem__("code_len", 14), lambda a: a["baselines"]["bihalf"][0].__setitem__("status", "UNESTABLISHED"),
              lambda a: a["baselines"].__setitem__("extra", [row(s) for s in (42, 43, 44)]), lambda a: a["ours_on"].append(row(43, .6))]
CPD_MUT = [lambda b: b["ours_on"][1].__setitem__("seed", 42), lambda b: b["ours_on"][0]["crosscheck"].__setitem__("ok", False),
           lambda b: b["ours_on"][2].__setitem__("code_len", 14), lambda b: b["baselines"].__setitem__("oh", []), lambda b: b.__setitem__("ours_off", []),
           lambda b: b["ours_off"][0].__setitem__("mAP_at_R", b["ours_off"][0]["mAP_at_R"] + 2e-6),
           lambda b: b["ours_off"][1].__setitem__("db_U_over_N", .3 + 1e-8), lambda b: b.__setitem__("R", 1000)]


@pytest.mark.parametrize("i", range(len(STORED_MUT)))
def test_stored_negative(tmp_path, monkeypatch, i):
    setup(tmp_path, monkeypatch, mut_stored=("flickr25k", STORED_MUT[i]))
    with pytest.raises((AssertionError, KeyError)):
        T.main()
    assert not (tmp_path / "CPDT_TABLE.json").exists()


@pytest.mark.parametrize("i", range(len(CPD_MUT)))
def test_cpd_negative(tmp_path, monkeypatch, i):
    setup(tmp_path, monkeypatch, mut_cpd=("nuswide", CPD_MUT[i]))
    with pytest.raises((AssertionError, KeyError)):
        T.main()
    assert not (tmp_path / "CPDT_TABLE.json").exists()


def test_coco_with_ours_off_refused(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, mut_cpd=("mscoco", lambda b: b.__setitem__("ours_off", [row(s, .6) for s in (42, 43, 44)])))
    with pytest.raises(AssertionError):
        T.main()
