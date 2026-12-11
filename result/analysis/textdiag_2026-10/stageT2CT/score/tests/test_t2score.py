"""T2CT scoring tool tests (2026-11-30). Real TCX scoring outputs are only READ (regressions: t2_table / t2_verdict with TC / BASE must
reproduce the TCX table rows and verdict items exactly; t2_near positive control and negatives on the real TCX codes, outputs in tmp_path);
everything else is synthetic in tmp_path. No model, no extraction.
Run: python -m pytest -q stageT2CT/score/tests/test_t2score.py"""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

H = os.environ.get("T2SCORE_DIR", "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/score")
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
X = f"{TD}/stageTCX/score/out"
sys.path.insert(0, H)
sys.path.insert(0, f"{TD}/stageTCX/score")
import t2_table as TB  # noqa: E402
import t2_verdict as V  # noqa: E402
import t2sr_check as CK  # noqa: E402
import t2sr_manifest as MB  # noqa: E402

PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
ENDPOINTS = [("coco", 4), ("coco", 19), ("coco", 44), ("coco", 59), ("nus", 4), ("nus", 9), ("nus", 59), ("flickr", 4), ("flickr", 9), ("flickr", 59)]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---------- regressions on the real TCX outputs ----------
@pytest.mark.parametrize("ds,ep", ENDPOINTS)
def test_table_reproduces_every_tcx_table(tmp_path, ds, ep):
    e3 = f"e{ep:03d}"
    out = tmp_path / "t.md"
    assert TB.main(["--dataset", ds, "--epoch", str(ep), "--t2", "TC", "--base", "BASE", "--score_dir", f"{X}/score/{ds}/{e3}",
                    "--verify_dir", f"{X}/verify/{ds}/{e3}", "--ctrl", "CTRL", "--out", str(out)]) == 0
    a, b = json.load(open(tmp_path / "t.json")), json.load(open(f"{X}/TCX_TABLE_{ds}_{e3}.json"))
    assert a["rows"] == b["rows"] and a["verify"] == b["verify"] and "N" not in a["rows"]


def test_verdict_reproduces_the_tcx_verdict(tmp_path):
    out = tmp_path / "v.json"
    assert V.main(["--tables", X, "--da", f"{X}/da", "--out", str(out)]) == 0
    a, b = json.load(open(out)), json.load(open(f"{X}/TCX_VERDICT.json"))
    J = lambda d: json.loads(json.dumps(d, default=str))  # noqa: E731
    for w in ("P", "L"):
        for d in ("coco", "nus"):
            for k in ("items", "na_pass", "ga_pass", "per_axis", "collision", "mAP"):
                assert J(a["judged"][w][d][k]) == J(b["judged"][w][d][k]), (w, d, k)
        assert J(a["judged"][w]["_verdict"]) == J(b["judged"][w]["_verdict"])
        assert J(a["reported_flickr"][w]) == J(b["reported_flickr"][w])
    assert a["combination"] == b["combination"]


def _near(tmp_path, s=42, score=None, base_seed=None, name="n.json"):
    sys.path.insert(0, H)
    import t2_near as N
    bs = s if base_seed is None else base_seed
    out = tmp_path / name
    rc = N.main(["--dataset", "nus", "--t2", f"TC_s{s}={X}/codes/nus/e009/TC_nus_s{s}.npz",
                 "--base", f"BASE_s{s}={X}/codes/nus/e009/BASE_nus_s{bs}.npz",
                 "--score", str(score or f"{X}/score/nus/e009/nus_TC_vs_BASE_s{s}.json"), "--out", str(out)])
    return rc, json.load(open(out))


def test_near_real_positive_control(tmp_path):
    rc, r = _near(tmp_path)
    assert rc == 0 and r["pass"] is True and all(r["gates"].values()) and len(r["gates"]) == 4 + 2 * 2
    for k, v in r["pairs"].items():
        for arm in v.values():
            assert arm["near"]["counts"]["tp"] >= arm["exact"]["counts"]["tp"] and arm["near"]["counts"]["sh"] == arm["exact"]["counts"]["sh"]


def test_near_counts_follow_the_hamming_le_1_rule_independently(tmp_path):
    """(scoring mutants run 1: the near threshold was not pinned) recount the near hits from the real codes with the SR masks."""
    rc, r = _near(tmp_path)
    assert rc == 0
    sys.path.insert(0, f"{TD}/stageSR")
    import sr_axes as AX
    import sr_data as D
    import sr_score as SS
    axes = AX.build_axes("nus")
    C = {n: dict(np.load(f"{X}/codes/nus/e009/{n}_nus_s42.npz")) for n in ("TC", "BASE")}
    q, g = SS.check_internal(C["TC"], axes["_paths"], D.DS_ROOT["nus"])
    for ax, m in (("object", 1), ("scene", 4)):
        share, judged = AX.share_judged(axes[ax], q, g)
        share = share & judged
        for n in ("TC", "BASE"):
            qs, gs = C[n]["q_dna"].reshape(-1, 5, 3)[:, m, :], C[n]["g_dna"].reshape(-1, 5, 3)[:, m, :]
            hd = (qs[:, None, :] != gs[None, :, :]).sum(-1)
            got = r["pairs"][f"slot{m}/{ax}"][f"{n}_s42"]
            assert got["near"]["counts"]["tp"] == int(((hd <= 1) & share).sum())
            assert got["exact"]["counts"]["tp"] == int(((hd == 0) & share).sum())
            assert got["near"]["counts"]["tp"] < int(((hd <= 2) & share).sum())


def test_near_refuses_tampered_stored_supports(tmp_path):
    p = tmp_path / "score.json"
    d = json.load(open(f"{X}/score/nus/e009/nus_TC_vs_BASE_s42.json"))
    d["models"]["TC_s42"]["pairs"]["slot1/object"]["recall_support"] += 1
    json.dump(d, open(p, "w"))
    rc, r = _near(tmp_path, score=p)
    assert rc == 1 and r["pass"] is False and "pairs" not in r
    assert [k for k, v in r["gates"].items() if not v] == ["TC_s42 slot1/object exact counts = sr_score stored supports"]


def test_near_refuses_codes_that_are_not_the_scored_inputs(tmp_path):
    rc, r = _near(tmp_path, score=f"{X}/score/nus/e009/nus_TC_vs_BASE_s43.json")
    assert rc == 1 and r["gates"]["code files = the sr_score JSON's recorded inputs (path and sha)"] is False


def _near_dir(tmp_path):
    nd = tmp_path / "near"
    nd.mkdir()
    for s in (42, 43, 44):
        rc, _ = _near(nd, s=s, name=f"nus_TC_vs_BASE_s{s}_near.json")
        assert rc == 0
    return nd


def test_table_near_rows_and_their_refusals(tmp_path):
    nd = _near_dir(tmp_path)
    args = ["--dataset", "nus", "--epoch", "9", "--t2", "TC", "--base", "BASE", "--score_dir", f"{X}/score/nus/e009",
            "--verify_dir", f"{X}/verify/nus/e009", "--ctrl", "CTRL", "--near_dir", str(nd)]
    assert TB.main(args + ["--out", str(tmp_path / "a.md")]) == 0
    a = json.load(open(tmp_path / "a.json"))
    assert a["rows"]["P"] == json.load(open(f"{X}/TCX_TABLE_nus_e009.json"))["rows"]["P"]
    assert sorted(a["rows"]["N"]) == ["slot1/object", "slot4/scene"] and all(len(v) == 3 for v in a["rows"]["N"].values())
    assert "NEAR pair metrics" in open(tmp_path / "a.md").read()
    p = nd / "nus_TC_vs_BASE_s43_near.json"
    keep = p.read_text()
    d = json.loads(keep)
    d["pass"] = False
    p.write_text(json.dumps(d))
    assert TB.main(args + ["--out", str(tmp_path / "b.md")]) == 1
    d = json.loads(keep)
    d["score"][1] = "0" * 64
    p.write_text(json.dumps(d))
    assert TB.main(args + ["--out", str(tmp_path / "c.md")]) == 1


# ---------- (supervision 68) real family names end to end, own - other, own-family verify records ----------
def _rename_tree(tmp_path, t2, base, ctrl):
    """Copies of the real TCX NUS e009 score / perquery / verify files with TC -> t2, BASE -> base, CTRL -> ctrl (schema unchanged)."""
    sd, vd = tmp_path / f"score_{t2}", tmp_path / f"verify_{t2}"
    sd.mkdir()
    vd.mkdir()
    for s in (42, 43, 44):
        d = json.load(open(f"{X}/score/nus/e009/nus_TC_vs_BASE_s{s}.json"))
        d["models"] = {k.replace("TC_", f"{t2}_").replace("BASE_", f"{base}_"): v for k, v in d["models"].items()}
        d["inputs"] = {k.replace("TC_", f"{t2}_").replace("BASE_", f"{base}_"): v for k, v in d["inputs"].items()}
        b = d.pop(f"bootstrap_vs_BASE_s{s}")
        d[f"bootstrap_vs_{base}_s{s}"] = {k.replace("TC_", f"{t2}_"): v for k, v in b.items()}
        d["population_check"]["inputs"] = [x.replace("TC_", f"{t2}_").replace("BASE_", f"{base}_") for x in d["population_check"]["inputs"]]
        json.dump(d, open(sd / f"nus_{t2}_vs_{base}_s{s}.json", "w"))
        z = np.load(f"{X}/score/nus/e009/nus_TC_vs_BASE_s{s}_perquery.npz")
        np.savez(sd / f"nus_{t2}_vs_{base}_s{s}_perquery.npz",
                 **{k.replace("TC_", f"{t2}_", 1).replace("BASE_", f"{base}_", 1): z[k] for k in z.files})
    for f in os.listdir(f"{X}/verify/nus/e009"):
        v = json.load(open(f"{X}/verify/nus/e009/{f}"))
        for old, new in (("TC_", f"{t2}_"), ("BASE_", f"{base}_"), ("CTRL_", f"{ctrl}_")):
            if v["name"].startswith(old):
                v["name"] = new + v["name"][len(old):]
        json.dump(v, open(vd / f"{v['name']}_verify.json", "w"))
    return sd, vd


def _near_named(nd, sd, t2, base):
    sys.path.insert(0, H)
    import t2_near as N
    for s in (42, 43, 44):
        assert N.main(["--dataset", "nus", "--t2", f"{t2}_s{s}={X}/codes/nus/e009/TC_nus_s{s}.npz",
                       "--base", f"{base}_s{s}={X}/codes/nus/e009/BASE_nus_s{s}.npz", "--score", str(sd / f"nus_{t2}_vs_{base}_s{s}.json"),
                       "--out", str(nd / f"nus_{t2}_vs_{base}_s{s}_near.json")]) == 0


def _renamed(rows, t2, base):
    s = json.dumps(rows).replace('"TC"', json.dumps(t2)).replace('"BASE"', json.dumps(base)).replace("TC_s", f"{t2}_s").replace("BASE_s", f"{base}_s")
    return json.loads(s)


@pytest.mark.parametrize("t2,base,ctrl,other", [("CURT2", "CURB", "CTRLCUR", ("CPDT2", "CPDB", "CTRLCPD")),
                                                ("CPDT2", "CPDB", "CTRLCPD", ("CURT2", "CURB", "CTRLCUR"))])
def test_table_with_the_real_family_names(tmp_path, t2, base, ctrl, other):
    """(T2S-TABLE-ARMS / T2S-REPORT-FAMILY) the real score schema under the family names: A / B CI rows, P, N and O rows, the markdown
    headers, and only this family's verify records although the other family's records sit in the same directory."""
    sd, vd = _rename_tree(tmp_path, t2, base, ctrl)
    osd, ovd = _rename_tree(tmp_path / "o" if (tmp_path / "o").mkdir() is None else None, *other)
    for f in os.listdir(ovd):
        shutil.copy(ovd / f, vd / f)
    nd = tmp_path / f"near_{t2}"
    nd.mkdir()
    _near_named(nd, sd, t2, base)
    out = tmp_path / "t.md"
    assert TB.main(["--dataset", "nus", "--epoch", "9", "--t2", t2, "--base", base, "--score_dir", str(sd), "--verify_dir", str(vd),
                    "--ctrl", ctrl, "--near_dir", str(nd), "--own_other", "--out", str(out)]) == 0
    a = json.load(open(tmp_path / "t.json"))
    ref = json.load(open(f"{X}/TCX_TABLE_nus_e009.json"))
    for L in ("A", "B", "P"):
        assert a["rows"][L] == _renamed(ref["rows"][L], t2, base), L
    assert sorted(a["verify"]) == sorted([f"{x}_nus_s{s}_e009" for x in (base, t2) for s in (42, 43, 44)] + [f"{ctrl}_nus_s42_e009"])
    assert not any(k.startswith(other[0]) or k.startswith(other[1]) or k.startswith(other[2]) for k in a["verify"])
    assert set(a["rows"]["N"]) == set(a["rows"]["O"]) == {"slot1/object", "slot4/scene"}
    md = out.read_text()
    assert f"s42 {t2} / {base} / Δ" in md and "TC / BASE" not in md and "own − other advantage" in md


def test_own_other_is_recomputed_independently(tmp_path):
    out = tmp_path / "t.md"
    assert TB.main(["--dataset", "nus", "--epoch", "9", "--t2", "TC", "--base", "BASE", "--score_dir", f"{X}/score/nus/e009",
                    "--verify_dir", f"{X}/verify/nus/e009", "--ctrl", "CTRL", "--own_other", "--out", str(out)]) == 0
    O = json.load(open(tmp_path / "t.json"))["rows"]["O"]
    z = np.load(f"{X}/score/nus/e009/nus_TC_vs_BASE_s42_perquery.npz")
    for ax, m in (("object", 1), ("scene", 4)):
        adv = {a: z[f"{a}_s42::B/slot{m}/{ax}/ap"] - np.mean([z[f"{a}_s42::B/slot{j}/{ax}/ap"] for j in (1, 2, 3, 4) if j != m], axis=0)
               for a in ("TC", "BASE")}
        r = O[f"slot{m}/{ax}"][0]
        ok = np.isfinite(adv["TC"]) & np.isfinite(adv["BASE"])
        assert r["n"] == int(ok.sum()) and abs(r["TC"] - float(np.nanmean(adv["TC"]))) < 1e-12
        assert abs(r["diff"] - float(np.mean(adv["TC"][ok] - adv["BASE"][ok]))) < 1e-9 and r["mark"] in ("▲", "▼", "○")


def test_own_other_excludes_a_query_with_an_undefined_slot(tmp_path):
    sd = tmp_path / "s"
    sd.mkdir()
    n = 6
    arr = {}
    for a in ("TC", "BASE"):
        for s in (42, 43, 44):
            for j in range(5):
                v = np.full(n, 0.5 if j == 1 else 0.2)
                if a == "TC" and j == 3:
                    v[2] = np.nan
                arr[f"{a}_s{s}::B/slot{j}/object/ap"] = v
                arr[f"{a}_s{s}::B/slot{j}/scene/ap"] = np.full(n, 0.3)
    for s in (42, 43, 44):
        np.savez(sd / f"nus_TC_vs_BASE_s{s}_perquery.npz", **{k: v for k, v in arr.items() if k.split("::")[0].endswith(f"_s{s}")})
        open(sd / f"nus_TC_vs_BASE_s{s}.json", "w").write("{}")
    rows = TB.own_other_rows(str(sd), "nus", "TC", "BASE")
    r = rows["slot1/object"][0]
    assert r["n"] == n - 1 and abs(r["TC"] - 0.3) < 1e-12 and abs(r["BASE"] - 0.3) < 1e-12


def test_table_refuses_a_missing_expected_verify_record(tmp_path):
    sd, vd = _rename_tree(tmp_path, "CURT2", "CURB", "CTRLCUR")
    os.unlink(vd / "CURB_nus_s43_e009_verify.json")
    assert TB.main(["--dataset", "nus", "--epoch", "9", "--t2", "CURT2", "--base", "CURB", "--score_dir", str(sd), "--verify_dir", str(vd),
                    "--ctrl", "CTRLCUR", "--out", str(tmp_path / "t.md")]) == 1


# ---------- (supervision 68 T2S-APPLIED-SHA) the PIN builder binds the approved source bytes ----------
def test_applied_sources_equal_the_approved_sha_on_the_real_files():
    import make_t2score_pins as PB
    amap = PB.applied_map()
    b = json.load(open(PB.TCSR_J))["sources"]
    now = {p: PB.sha(p) for p in b}
    changed = [p for p, h in b.items() if now[p] != h]
    assert changed and PB.applied_problems(now, changed, amap) == []
    assert all(os.path.realpath(p) in amap for p in changed)


def test_applied_check_refuses_other_bytes_on_an_allowed_path_and_unapproved_changes(tmp_path):
    import make_t2score_pins as PB
    f, g = tmp_path / "model_siglip2.py", tmp_path / "other.py"
    f.write_text("approved\n")
    g.write_text("x\n")
    amap = {os.path.realpath(f): PB.sha(f)}
    assert PB.applied_problems({str(f): PB.sha(f)}, [str(f)], amap) == []
    f.write_text("changed after approval\n")
    assert PB.applied_problems({str(f): PB.sha(f)}, [str(f)], amap) == [
        (str(f), "in the applied T2CT set but its current bytes differ from the approved sha")]
    assert PB.applied_problems({str(f): PB.sha(f)}, [], amap) == [
        (str(f), "in the applied T2CT set but its current bytes differ from the approved sha")]
    assert PB.applied_problems({str(g): PB.sha(g)}, [str(g)], {}) == [(str(g), "changed since PINS_TCRTSR and not in the applied T2CT set")]


def test_pin_builder_checks_the_applied_record_before_issuing():
    txt = open(os.path.join(H, "make_t2score_pins.py")).read()
    body = txt.split("def main():", 1)[1]
    i_rec, i_prob, i_write = body.index("if sha(APPLIED) != APPLIED_SHA:"), body.index("probs = applied_problems(src, changed, amap)"), body.index('open(js + ".tmp", "x")')
    assert i_rec < i_prob < i_write and "if probs:" in body[i_prob:i_write]


# ---------- verdict: near items and family names on synthetic tables ----------
def _write(tmp_path, spec, near=None, t2="CURT2", base="CURB", prefix="T2_TABLE_CUR", with_near=True):
    """spec[ds][ep] = {axis: (e1, u1, pr, marks)}; near[ds][ep] = {axis: (near_e1, near_u1)}"""
    tdir, ddir = tmp_path / "t", tmp_path / "d"
    tdir.mkdir(exist_ok=True)
    ddir.mkdir(exist_ok=True)
    for ds in V.DATASETS:
        for ep in (V.PRIMARY[ds], 59):
            rows = {"P": {}, "B": {}}
            if with_near:
                rows["N"] = {}
            for k in V.OWN[ds]:
                e1, u1, pr, marks = spec.get(ds, {}).get(ep, {}).get(k, ([.01] * 3, [-.01] * 3, [.01] * 3, ["○"] * 3))
                rows["P"][k] = [{"E1": {"diff": e1[i]}, "U1": {"diff": u1[i]}, "precision": {"diff": pr[i]}, "counts": {}} for i in range(3)]
                rows["B"][k] = [{"mark": marks[i]} for i in range(3)]
                if with_near:
                    ne1, nu1 = (near or {}).get(ds, {}).get(ep, {}).get(k, ([.02] * 3, [-.02] * 3))
                    rows["N"][k] = [{"E1": {"diff": ne1[i]}, "U1": {"diff": nu1[i]}, "precision": {"diff": .01}, "counts": {}} for i in range(3)]
            ver = {f"{arm}_{ds}_s{s}_e{ep:03d}": {"pass": True, "values": {"legacy_in_extraction": .6}} for arm in (t2, base) for s in V.SEEDS}
            json.dump({"rows": rows, "verify": ver}, open(tdir / f"{prefix}_{ds}_e{ep:03d}.json", "w"))
            for arm in (t2, base):
                for s in V.SEEDS:
                    json.dump({"BIOG": {"unrelated_colliding_pairs": 100 if arm == base else 90, "unrelated_pairs": 1000}},
                              open(ddir / f"collision_{ds}_e{ep:03d}_{arm}_s{s}.json", "w"))
    return str(tdir), str(ddir)


def _vrun(tmp_path, spec=None, near=None, **kw):
    tdir, ddir = _write(tmp_path, spec or {}, near, **kw)
    out = tmp_path / "v.json"
    t2, base, prefix = kw.get("t2", "CURT2"), kw.get("base", "CURB"), kw.get("prefix", "T2_TABLE_CUR")
    assert V.main(["--tables", tdir, "--da", ddir, "--t2", t2, "--base", base, "--prefix", prefix, "--require_near", "--out", str(out)]) == 0
    return json.load(open(out))


def test_verdict_near_pass_and_labels(tmp_path):
    r = _vrun(tmp_path)
    v = r["judged"]["P"]["_verdict"]
    assert v["na_pass"] and v["nap_pass"] and v["near_label"] == "근접 공유 조건 충족" and r["combination"]["nap"] == "두 길이 모두 성립"
    assert r["arms"] == {"t2": "CURT2", "base": "CURB", "table_prefix": "T2_TABLE_CUR"}


def test_verdict_near_only(tmp_path):
    flat = ([.01, -.01, .01], [-.01] * 3, [-.01, .01, .01], ["○"] * 3)                    # exact B1 / A1 fail on every axis
    r = _vrun(tmp_path, {"nus": {9: {k: flat for k in V.OWN["nus"]}}})
    v = r["judged"]["P"]["_verdict"]
    assert not v["na_pass"] and not v["ga_pass"] and v["nap_pass"] and v["near_label"] == "근접 공유 조건 충족, 정확 공유 개선 조건 미충족"
    assert "B1" in v["failed_items"]["nus"] and "B1n" not in v["failed_items"]["nus"]


@pytest.mark.parametrize("ne1,nu1,item,want", [([-.01] * 3, [-.02] * 3, "B2n", False), ([.01, None, .01], [-.02] * 3, "B2n", V.NE),
                                               ([.02] * 3, [.01] * 3, "C1n", False), ([.02] * 3, [None, -.01, -.01], "C1n", V.NE),
                                               ([.02, -.01, .02], [-.02] * 3, "B1n", True)])
def test_verdict_near_items(tmp_path, ne1, nu1, item, want):
    r = _vrun(tmp_path, near={"coco": {44: {"slot3/A": (ne1, nu1)}}})
    assert r["judged"]["P"]["coco"]["items"][item] == want


def test_verdict_near_needs_the_common_guards(tmp_path):
    """(scoring mutants run 1) (나′) also needs C2-C4: a failed mAP guard blocks it."""
    tdir, ddir = _write(tmp_path, {})
    p = os.path.join(tdir, "T2_TABLE_CUR_nus_e009.json")
    d = json.load(open(p))
    for s in V.SEEDS:
        d["verify"][f"CURT2_nus_s{s}_e009"]["values"]["legacy_in_extraction"] = 0.5
    json.dump(d, open(p, "w"))
    out = tmp_path / "v.json"
    assert V.main(["--tables", tdir, "--da", ddir, "--t2", "CURT2", "--base", "CURB", "--prefix", "T2_TABLE_CUR", "--require_near",
                   "--out", str(out)]) == 0
    r = json.load(open(out))["judged"]["P"]
    assert r["nus"]["items"]["C3"] is False and r["nus"]["items"]["B1n"] is True and r["nus"]["nap_pass"] is False
    assert r["_verdict"]["nap_pass"] is False and r["_verdict"]["near_label"] == "근접 공유 조건 미충족"


def test_verdict_near_b1n_needs_half_the_axes(tmp_path):
    no = ([.01, -.01, .01], [-.02] * 3)
    r = _vrun(tmp_path, near={"coco": {44: {"slot1/O": no, "slot3/A": no}}})
    assert r["judged"]["P"]["coco"]["items"]["B1n"] is False and r["judged"]["P"]["coco"]["n_axes_near_E1_up3"] == 1


def test_verdict_require_near_refuses_tables_without_near_rows(tmp_path):
    tdir, ddir = _write(tmp_path, {}, with_near=False)
    with pytest.raises(KeyError, match="near rows N missing"):
        V.main(["--tables", tdir, "--da", ddir, "--t2", "CURT2", "--base", "CURB", "--prefix", "T2_TABLE_CUR", "--require_near",
                "--out", str(tmp_path / "v.json")])


def test_verdict_family_reads_only_its_own_files(tmp_path):
    (tmp_path / "x").mkdir()
    _write(tmp_path / "x", {}, t2="CPDT2", base="CPDB", prefix="T2_TABLE_CPD")
    tdir, ddir = _write(tmp_path, {})
    for f in os.listdir(tmp_path / "x" / "t"):
        shutil.copy(tmp_path / "x" / "t" / f, tdir)
    for f in os.listdir(tmp_path / "x" / "d"):
        shutil.copy(tmp_path / "x" / "d" / f, ddir)
    bad = json.load(open(os.path.join(tdir, "T2_TABLE_CPD_coco_e044.json")))
    for k in bad["rows"]["P"]:
        for r in bad["rows"]["P"][k]:
            r["E1"]["diff"] = -1.0
    json.dump(bad, open(os.path.join(tdir, "T2_TABLE_CPD_coco_e044.json"), "w"))
    out = tmp_path / "v.json"
    assert V.main(["--tables", tdir, "--da", ddir, "--t2", "CURT2", "--base", "CURB", "--prefix", "T2_TABLE_CUR", "--require_near",
                   "--out", str(out)]) == 0
    assert json.load(open(out))["judged"]["P"]["_verdict"]["na_pass"] is True


# ---------- checker ----------
def _entry(ref="new_run", **over):
    e = {"name": "CPDB_nus_s42_e009", "epoch": 9, "dataset": "nus", "epoch_dir": "/r/261128+nuswide_setting1_td1_x+bs+64/epoch_ckpt/e009",
         "checkpoint_sha256": "a" * 64, "n_query": 1050, "n_gallery": 9450, "reference": {"kind": ref, "legacy_mAP_at_R": 0.7}}
    e.update(over)
    return e


def _side(**over):
    s = {"wrapper": {"mode": "BIOG"}, "device": "cpu", "result_dir": "/x/261128+nuswide_setting1_td1_x+bs+64/epoch_ckpt/e009",
         "checkpoint_sha256": "a" * 64, "epoch": 9, "n_query": 1050, "n_gallery": 9450, "dataset": "NUSWIDE", "legacy_mAP_at_R": 0.7,
         "imported_sources": {"/p": "h"}}
    s.update(over)
    return s


C0 = {"compat": {"legacy_mAP_at_R": 0.7}}


@pytest.mark.parametrize("kind", ["attempt2_code_gate", "stored_code_gate"])
def test_stored_code_gates(kind):
    a = {"q_dna": np.zeros((2, 15), np.int8)}
    r = CK.verify(_entry(kind), _side(), C0, {"/p": "h"}, a, copy.deepcopy(a))
    assert r["pass"] and r["gate"]["stored_arrays_equal"] and r["report"]["stored_kind"] == kind
    assert not CK.verify(_entry(kind), _side(), C0, {"/p": "h"}, a, {"q_dna": np.ones((2, 15), np.int8)})["pass"]
    assert not CK.verify(_entry(kind), _side(), C0, {"/p": "h"}, a, None)["pass"]
    e = _entry(kind)
    e["reference"]["legacy_mAP_at_R"] = 0.7 + 1e-8
    assert not CK.verify(e, _side(), C0, {"/p": "h"}, a, copy.deepcopy(a))["pass"]


def test_report_compare_is_reported_never_gated():
    a = {"q_dna": np.zeros((2, 15), np.int8)}
    e = _entry("new_run", report_compare={"code": "/c", "code_sha256": "x"})
    r = CK.verify(e, _side(), C0, {"/p": "h"}, a, None, {"q_dna": np.ones((2, 15), np.int8)})
    assert r["pass"] and r["report"]["report_only_vs_attempt2_current"]["equal"] is False
    assert not any("report" in k for k in r["gate"])


def _files(tmp_path, mix_line):
    d = tmp_path / "run" / "epoch_ckpt" / "e009"
    d.mkdir(parents=True)
    (d / "model_state_dict.pth").write_bytes(b"w")
    h = hashlib.sha256(b"w").hexdigest()
    (d / "model_state_dict.pth.runtime.json").write_text(json.dumps({"checkpoint_sha256": h, "checkpoint_epoch_zero_based": 9}))
    (d / "args.txt").write_text("lr---------0.001\n" + (mix_line + "\n" if mix_line else ""))
    (tmp_path / "run" / "config.pt").write_bytes(b"c")
    code = tmp_path / "ref.npz"
    np.savez(code, q_dna=np.zeros((2, 15), np.int8))
    (tmp_path / "ref.json").write_text("{}")
    e = {"name": "CURT2_nus_s42_e009", "epoch": 9, "checkpoint": str(d / "model_state_dict.pth"), "checkpoint_sha256": h,
         "runtime": str(d / "model_state_dict.pth.runtime.json"), "args": str(d / "args.txt"), "config": str(tmp_path / "run" / "config.pt"),
         "reference": {"kind": "stored_code_gate", "code": str(code), "code_sha256": sha(code), "sidecar": str(tmp_path / "ref.json"),
                       "sidecar_sha256": sha(tmp_path / "ref.json")}, "out_npz": str(tmp_path / "out.npz"), "mix_expected": "top2_weighted"}
    for k in ("runtime", "args", "config"):
        e[f"{k}_sha256"] = CK.sha(e[k])
    return e


def test_entry_check_mix_rule(tmp_path):
    e = _files(tmp_path, "codon_input_mix--------top2_weighted")
    assert CK.entry_check(e) == []
    e2 = dict(e, mix_expected="top1")
    assert any("codon_input_mix" in x for x in CK.entry_check(e2))
    e3 = {k: v for k, v in e.items() if k != "mix_expected"}
    assert any("codon_input_mix" in x for x in CK.entry_check(e3))


def test_entry_check_absent_mix_key(tmp_path):
    e = _files(tmp_path, None)
    assert any("codon_input_mix" in x for x in CK.entry_check(e))
    assert CK.entry_check(dict(e, mix_expected=None)) == []


def test_entry_check_refuses_changed_stored_and_report_codes(tmp_path):
    e = _files(tmp_path, "codon_input_mix--------top2_weighted")
    e["report_compare"] = {"code": e["reference"]["code"], "code_sha256": e["reference"]["code_sha256"]}
    assert CK.entry_check(e) == []
    np.savez(e["reference"]["code"], q_dna=np.ones((2, 15), np.int8))
    bad = CK.entry_check(e)
    assert any("stored reference" in x for x in bad) and any("report-only" in x for x in bad)


def test_entry_check_refuses_an_unknown_reference_kind_with_or_without_a_report(tmp_path):
    """(development finding) the report-only block must not swallow the unknown-kind refusal."""
    e = _files(tmp_path, "codon_input_mix--------top2_weighted")
    e["reference"] = {"kind": "something_else"}
    assert any("unknown reference kind" in x for x in CK.entry_check(e))
    e["report_compare"] = {"code": str(tmp_path / "ref.npz"), "code_sha256": sha(tmp_path / "ref.npz")}
    assert any("unknown reference kind" in x for x in CK.entry_check(e))
    e["reference"] = {"kind": "new_run"}
    assert CK.entry_check(e) == []


def test_static_requires_stored_and_report_codes_pinned(tmp_path):
    e = _files(tmp_path, "codon_input_mix--------top2_weighted")
    e["report_compare"] = {"code": str(tmp_path / "rep.npz"), "code_sha256": "r" * 64}
    np.savez(tmp_path / "rep.npz", q_dna=np.zeros((2, 15), np.int8))
    e["report_compare"]["code_sha256"] = sha(tmp_path / "rep.npz")
    pins = {e[k]: e[f"{k}_sha256"] for k in ("checkpoint", "runtime", "args", "config")}
    res = CK.static_check({"entries": [e]}, pins)[e["name"]]
    assert any("stored reference code" in x for x in res) and any("report-only" in x for x in res)
    pins.update({e["reference"]["code"]: e["reference"]["code_sha256"], e["reference"]["sidecar"]: e["reference"]["sidecar_sha256"],
                 e["report_compare"]["code"]: e["report_compare"]["code_sha256"]})
    assert CK.static_check({"entries": [e]}, pins)[e["name"]] == []


# ---------- manifest builder on a synthetic result tree ----------
def _ckpt(epd, run, ep, tag_mix):
    os.makedirs(epd, exist_ok=True)
    ck = os.path.join(epd, "model_state_dict.pth")
    open(ck, "wb").write(f"{run}:{ep}".encode())
    json.dump({"checkpoint_sha256": sha(ck), "checkpoint_epoch_zero_based": ep, "checkpoint_path": ck}, open(ck + ".runtime.json", "w"))
    open(os.path.join(epd, "args.txt"), "w").write("lr-----------0.001\n" + (f"codon_input_mix-------{tag_mix}\n" if tag_mix else ""))
    return ck


def _stored(path_stem, ck):
    np.savez(path_stem + ".npz", q_dna=np.zeros((2, 15), np.int8))
    json.dump({"npz_sha256": sha(path_stem + ".npz"), "checkpoint_sha256": sha(ck), "legacy_mAP_at_R": 0.6}, open(path_stem + ".json", "w"))


def synth_tree(root, mutate=None):
    R, A2d = os.path.join(root, "R"), os.path.join(root, "A2")
    os.makedirs(R)
    os.makedirs(A2d)
    G = {"complete": True, "missing": [], "entries": []}
    for ds in ("coco", "nus", "flickr"):
        P = MB.PRIMARY[ds]
        for nm, run, stem in (("CTRLCUR", f"{MB.OLD_CURRENT[ds]}+{MB.DSNAME[ds]}_setting1_td1_{ds}_{MB.RECIPE[ds]}_N{P}_s42{MB.SUF}", "CURRENT"),
                              ("CTRLCPD", f"261124+{MB.DSNAME[ds]}_setting1_td1_{ds}_{MB.RECIPE[ds]}CPD_N{P}_s42{MB.SUF}", "CPD")):
            rd = os.path.join(R, run)
            ck = _ckpt(os.path.join(rd, "epoch_ckpt", f"e{P:03d}"), run, P, None)
            open(os.path.join(rd, "config.pt"), "wb").write(b"cfg")
            _stored(os.path.join(A2d, f"{stem}_{ds}_s42"), ck)
        for a, tag, mix in MB.ARMS:
            for s in MB.SEEDS:
                date = {"CURB": "261129", "CURT2": "261130", "CPDB": "261128", "CPDT2": "261130"}[a]
                run = f"{date}+{MB.DSNAME[ds]}_setting1_td1_{ds}_{MB.RECIPE[ds]}{tag}_N59_s{s}{MB.SUF}"
                rd = os.path.join(R, run)
                os.makedirs(rd, exist_ok=True)
                open(os.path.join(rd, "config.pt"), "wb").write(b"cfg")
                codes = {}
                for ep in MB.EPOCHS[ds]:
                    m = mix
                    if mutate == "t2_mix_top1" and a == "CURT2" and ds == "nus" and s == 43 and ep == 59:
                        m = "top1"
                    ck = _ckpt(os.path.join(rd, "epoch_ckpt", f"e{ep:03d}"), run, ep, m)
                    if a == "CPDB":
                        stem = os.path.join(root, "TCX", ds, f"e{ep:03d}", f"BASE_{ds}_s{s}")
                        os.makedirs(os.path.dirname(stem), exist_ok=True)
                        _stored(stem, ck)
                        codes[f"e{ep:03d}"] = {"path": stem + ".npz", "sha256": sha(stem + ".npz")}
                    if a == "CURB" and ep == P:
                        np.savez(os.path.join(A2d, f"CURRENT_{ds}_s{s}.npz"), q_dna=np.zeros((2, 15), np.int8)) if s != 42 else None
                if a == "CPDB":
                    G["entries"].append({"dataset": ds, "seed": s, "run": rd, "cpdb_tag": f"td1_{ds}_{MB.RECIPE[ds]}CPDXB_N59_s{s}",
                                         "tcx_sr_codes": codes})
    gp = os.path.join(root, "GREUSE_MANIFEST.json")
    json.dump(G, open(gp, "w"))
    if mutate == "tcx_code_changed":
        p = G["entries"][4]["tcx_sr_codes"]["e009"]["path"]
        np.savez(p, q_dna=np.ones((2, 15), np.int8))
    return R, A2d, gp


def test_manifest_builder_on_a_synthetic_tree(tmp_path):
    R, A2d, gp = synth_tree(str(tmp_path))
    m = MB.build(result=R, out_codes=str(tmp_path / "codes"), a2=A2d, greuse=gp, greuse_sha=sha(gp))
    E = m["entries"]
    assert len(E) == 126
    assert m["families"] == MB.FAMILIES == {"CUR": ("CURT2", "CURB"), "CPD": ("CPDT2", "CPDB")}
    by_ds = {ds: [e for e in E if e["dataset"] == ds] for ds in ("coco", "nus", "flickr")}
    assert [len(by_ds[d]) for d in ("coco", "nus", "flickr")] == [50, 38, 38]
    for ds, es in by_ds.items():
        assert [e["arm"] for e in es[:2]] == ["CTRLCUR", "CTRLCPD"] and all(e["reference"]["kind"] == "attempt2_code_gate" for e in es[:2])
        assert all(e["mix_expected"] is None for e in es[:2])
    for e in E[2:]:
        if e["arm"] == "CPDB":
            assert e["reference"]["kind"] == "stored_code_gate" and e["mix_expected"] is None
        elif e["arm"] in ("CURT2", "CPDT2"):
            assert e["reference"]["kind"] == "new_run" and e["mix_expected"] == "top2_weighted"
        elif e["arm"] == "CURB":
            assert e["mix_expected"] == "top1" and (("report_compare" in e) == (e["epoch"] == MB.PRIMARY[e["dataset"]]))
    assert len({e["out_npz"] for e in E}) == 126 and len({e["name"] for e in E}) == 126


@pytest.mark.parametrize("mutate,msg", [("t2_mix_top1", "codon_input_mix"), ("tcx_code_changed", "TCX code changed")])
def test_manifest_builder_refusals(tmp_path, capsys, mutate, msg):
    R, A2d, gp = synth_tree(str(tmp_path), mutate)
    with pytest.raises(SystemExit) as ex:
        MB.build(result=R, out_codes=str(tmp_path / "codes"), a2=A2d, greuse=gp, greuse_sha=sha(gp))
    assert msg in str(ex.value)


def test_manifest_builder_refuses_another_greuse_record(tmp_path):
    R, A2d, gp = synth_tree(str(tmp_path))
    with pytest.raises(SystemExit):
        MB.build(result=R, out_codes=str(tmp_path / "codes"), a2=A2d, greuse=gp, greuse_sha="0" * 64)


# ---------- runner (static) ----------
RUNNER = os.path.join(H, "run_t2score.sh")


def test_runner_environment_and_model_calls():
    txt = open(RUNNER).read()
    exp = [l for l in txt.splitlines() if l.startswith("export ")]
    assert len(exp) == 1 and all(x in exp[0] for x in ("CUDA_VISIBLE_DEVICES= ", "GDNA_NUM_SEMANTIC_PARTS=5", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1"))
    lines = txt.splitlines()
    for script in ("postbio_score.py --mode BIOG", "collision_decomp.py", "u2_usage.py", "t2_near.py\" --dataset"):
        idx = [i for i, l in enumerate(lines) if script in l and not l.lstrip().startswith("#")]
        assert len(idx) == 1, (script, idx)
        ctx = " ".join(lines[max(0, idx[0] - 1): idx[0] + 1])
        assert "timeout --kill-after=60" in ctx and "-u PYTHONPATH" in ctx, (script, ctx)


def test_runner_streams_families_and_verdicts():
    txt = open(RUNNER).read()
    assert "for ds in coco nus flickr; do for fam in CUR CPD; do stream $ds $fam" in txt
    assert '"CUR": ("CTRLCUR", "CURB", "CURT2"), "CPD": ("CTRLCPD", "CPDB", "CPDT2")' in txt
    assert 'ref["kind"] in ("attempt2_code_gate", "stored_code_gate")' in txt
    v = [l for l in txt.splitlines() if "t2_verdict.py" in l and not l.lstrip().startswith("#")]
    assert len(v) == 2 and all("--require_near" in l for l in v)
    assert any("--t2 CURT2 --base CURB --prefix T2_TABLE_CUR" in l for l in v) and any("--t2 CPDT2 --base CPDB --prefix T2_TABLE_CPD" in l for l in v)
    assert 'return 21; }' in txt and '--ctrl "CTRL$fam" --near_dir "$nd" --own_other' in txt


def test_runner_family_verdict_needs_only_its_own_streams(tmp_path):
    """A failed CPD stream (e.g. the G-reuse bridge) gives no CPD verdict but does not block the CUR verdict; the run still exits 20.
    Exercised on the runner's own post-stream block with a stub python that records the verdict calls."""
    txt = open(RUNNER).read()
    seg = txt.split("pids=(); names=()\n", 1)[1].split('sha256sum -c --quiet "$PINS"; PRC=$?', 1)[0]
    stub = tmp_path / "py"
    stub.write_text("#!/usr/bin/env bash\necho \"$@\" >> " + str(tmp_path / "calls.txt") + "\nexit 0\n")
    stub.chmod(0o755)
    out = tmp_path / "out"
    out.mkdir()
    prog = ("set -u\nPY=" + str(stub) + "\nT=/t\nOUT=" + str(out) + "\n"
            "stream() { case \"$1_$2\" in nus_CPD) return 12 ;; *) return 0 ;; esac; }\n" + seg + "echo SRC=$src VRC=$vrc\n")
    r = subprocess.run(["bash", "-c", prog], capture_output=True, text=True, timeout=60)
    calls = (tmp_path / "calls.txt").read_text() if (tmp_path / "calls.txt").exists() else ""
    assert "SRC=20 VRC=0" in r.stdout and "no CPD verdict" in r.stdout, r.stdout + r.stderr
    assert "--t2 CURT2 --base CURB" in calls and "CPDT2" not in calls


def test_runner_exits_20_after_a_failed_stream_once_pins_and_caps_are_checked():
    lines = [l.strip() for l in open(RUNNER).read().splitlines()]
    i_pins = lines.index("[ $PRC -eq 0 ] || exit 12")
    i_src = lines.index('[ $src -eq 0 ] || { echo "[t2score] at least one stream failed (its family has no verdict)"; exit 20; }')
    i_v = lines.index("[ $vrc -eq 0 ] || exit 16")
    i_done = [k for k, l in enumerate(lines) if l.startswith('echo "[t2score] all done')][0]
    assert i_pins < i_src < i_v < i_done and lines[i_done + 1] == "exit 0"


def test_runner_checks_the_caps():
    txt = open(RUNNER).read()
    sr = [l for l in txt.splitlines() if '"$CAP" --cap 2147483648' in l]
    da = [l for l in txt.splitlines() if '"$CAP" --cap 209715200' in l]
    assert len(sr) == 1 and all(x in sr[0] for x in ('--dir "$OUT/codes"', '--dir "$OUT/verify"', '--dir "$OUT/score"', '--dir "$OUT/near"'))
    assert len(da) == 1 and '--dir "$OUT/da"' in da[0] and "3221225472" in txt


def test_runner_refuses_an_unfilled_manifest_sha(tmp_path):
    txt = open(RUNNER).read()
    if "@MAN_SHA@" not in txt:
        pytest.skip("manifest sha already filled")
    r = subprocess.run(["bash", RUNNER], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "placeholder" in r.stdout and not os.path.exists(os.path.join(H, "out"))
