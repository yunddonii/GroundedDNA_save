"""Focused tests of the RO / TSOT scoring package (stageRO/score). CPU; no arm file is read: the end-to-end primary tests use the T2CT
STORED BASE codes (known base values) as the base and a deliberately edited copy as the 'arm'. Package files are located relative to this
test file, so a mutant battery can run the same tests on a scratch copy.
Run: GDNA_NUM_SEMANTIC_PARTS=5 CUDA_VISIBLE_DEVICES= python -m pytest -p no:cacheprovider tests/test_roscore.py --basetemp <scratch>"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

os.environ.setdefault("GDNA_NUM_SEMANTIC_PARTS", "5")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
T2OUT = os.path.join(TD, "stageT2CT", "score", "out", "codes")
PY = sys.executable


def load(name):
    spec = importlib.util.spec_from_file_location(f"roscore_test_{name}", os.path.join(PKG, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P = load("ro_primary")
C = load("ro_check")
TB = load("ro_table")
V = load("ro_verdict")
MF = load("ro_manifest")
SM, D, SS, CT, CS, ND = P.mods()


# ------------------------------------------------------------------ primary counting vs an independent recount
def recount_coco(qd, gd, S):
    out = np.zeros(len(qd), dtype=np.int64)
    for i in range(len(qd)):
        med = np.sort(S[i])[(len(S[i]) - 1) // 2] if len(S[i]) % 2 else 0.5 * (np.sort(S[i])[len(S[i]) // 2 - 1] + np.sort(S[i])[len(S[i]) // 2])
        for j in range(len(gd)):
            if (qd[i] == gd[j]).all() and S[i, j] < med:
                out[i] += 1
    return out


def recount_labels(qd, gd, ql, gl):
    out = np.zeros(len(qd), dtype=np.int64)
    for i in range(len(qd)):
        for j in range(len(gd)):
            if (qd[i] == gd[j]).all() and ql[i].sum() > 0 and gl[j].sum() > 0 and not (ql[i] & gl[j]).any():
                out[i] += 1
    return out


def synth(seed, nq=40, ng=120, alphabet=2):
    r = np.random.default_rng(seed)
    qd = r.integers(0, alphabet, (nq, 15)).astype(np.int8)
    gd = r.integers(0, alphabet, (ng, 15)).astype(np.int8)
    gd[: ng // 3] = qd[r.integers(0, nq, ng // 3)]                    # many exact ties
    qd[:, 4:] = 0
    gd[:, 4:] = 0
    return r, qd, gd


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_primary_coco_count_matches_recount(seed):
    r, qd, gd = synth(seed)
    S = r.normal(size=(len(qd), len(gd)))
    S[:, :5] = S[:, :1]                                                 # ties in similarity, incl. at the median
    cnt, d0 = P.per_query_counts(SM.hamming(qd, gd) == 0, P.coco_low_mask(S))
    assert np.array_equal(cnt, recount_coco(qd, gd, S))
    assert np.array_equal(d0, (SM.hamming(qd, gd) == 0).sum(1))
    assert cnt.sum() > 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_primary_label_count_matches_recount(seed):
    r, qd, gd = synth(seed)
    ql = (r.random((len(qd), 6)) < .25).astype(np.int8)
    gl = (r.random((len(gd), 6)) < .25).astype(np.int8)
    ql[:5] = 0
    gl[:7] = 0                                                          # unlabelled rows on both sides
    cnt, _ = P.per_query_counts(SM.hamming(qd, gd) == 0, P.label_disjoint_valid(ql, gl))
    assert np.array_equal(cnt, recount_labels(qd, gd, ql.astype(bool), gl.astype(bool)))
    assert cnt.sum() > 0 and (cnt[:5] == 0).all()


def test_primary_label_count_equals_nus_diag_d5_when_all_labelled():
    r, qd, gd = synth(5)
    ql = (r.random((len(qd), 6)) < .3).astype(np.int8)
    gl = (r.random((len(gd), 6)) < .3).astype(np.int8)
    ql[ql.sum(1) == 0, 0] = 1
    gl[gl.sum(1) == 0, 1] = 1
    cnt, _ = P.per_query_counts(SM.hamming(qd, gd) == 0, P.label_disjoint_valid(ql, gl))
    relm = SM.legacy_label_relevance(ql, gl)
    Dm = SM.hamming(qd, gd)
    for i in range(len(qd)):
        v = ND.query_eval(Dm[i], relm[i])
        if v is not None:                                               # D5: t0 - r0 (label-disjoint d = 0 pairs) of AP-valid queries
            assert cnt[i] == int(v[ND.FI["t0"]]) - int(v[ND.FI["r0"]])


def test_primary_met_rule():
    assert P.primary_met({"n": 10, "hi": -1e-12}) is True
    assert P.primary_met({"n": 10, "hi": 0.0}) is False
    assert P.primary_met({"n": 10, "hi": 0.3}) is False
    assert P.primary_met({"n": 0, "hi": None}) is False


def edited_arm(src, dst, seed):
    z = dict(np.load(src, allow_pickle=False))
    r = np.random.default_rng(seed)
    gi = r.choice(len(z["g_dna"]), 400, replace=False)
    qi = r.integers(0, len(z["q_dna"]), 400)
    z["g_dna"] = z["g_dna"].copy()
    z["g_dna"][gi] = z["q_dna"][qi]                                     # new exact ties
    np.savez(dst, **z)
    return z


def run_primary(tmp_path, ds, base_src, extra=()):
    arm = edited_arm(base_src, str(tmp_path / "arm.npz"), 3)
    out = str(tmp_path / "prim.json")
    rc = P.main(["--dataset", ds, "--arm", f"X_s42={tmp_path / 'arm.npz'}", "--base", f"B_s42={base_src}", "--out", out, *extra])
    return rc, json.load(open(out)), arm, dict(np.load(base_src, allow_pickle=False))


@pytest.mark.parametrize("ds,ep", [("nus", "e009"), ("flickr", "e009")])
def test_primary_end_to_end_labels(tmp_path, ds, ep):
    src = os.path.join(T2OUT, ds, ep, f"CURB_{ds}_s42.npz")
    rc, J, arm, base = run_primary(tmp_path, ds, src)
    assert rc == 0 and J["pass"] is True and all(v is True for v in J["gates"].values())
    ql, gl = base["q_labels"].astype(bool), base["g_labels"].astype(bool)
    valid = ql.any(1)
    rows = {}
    for nm, z in (("X_s42", arm), ("B_s42", base)):
        d0 = np.zeros((len(ql), len(gl)), bool)
        for i in range(len(ql)):
            d0[i] = (z["g_dna"] == z["q_dna"][i]).all(1)
        dis = ql.any(1)[:, None] & gl.any(1)[None, :] & ~((ql.astype(int) @ gl.T.astype(int)) > 0)
        rows[nm] = (d0 & dis).sum(1)[valid]
        assert J["primary"]["descriptive"][nm]["total_count"] == int(rows[nm].sum())
    d = (rows["X_s42"] - rows["B_s42"]).astype(float)
    idx = np.random.default_rng(0).integers(0, len(d), (1000, len(d)))
    b = J["primary"]["bootstrap_arm_minus_base"]
    assert b["n"] == int(valid.sum()) and abs(b["diff"] - d.mean()) < 1e-12
    assert abs(b["lo"] - np.quantile(d[idx].mean(1), .025)) < 1e-12 and abs(b["hi"] - np.quantile(d[idx].mean(1), .975)) < 1e-12
    assert J["primary"]["met"] == (b["hi"] < 0)
    assert J["guards_from_codes"]["s10"]["met"] == "n/a"
    assert J["primary"]["n_query_used"] + J["primary"]["n_query_excluded"] == len(ql)


def test_primary_end_to_end_coco(tmp_path):
    src = os.path.join(T2OUT, "coco", "e044", "CURB_coco_s42.npz")
    rc, J, arm, base = run_primary(tmp_path, "coco", src)
    assert rc == 0 and J["pass"] is True
    E = np.load(P.EMB)
    M = E["mean_emb"].astype(np.float64)
    S = M[:1000] @ M[1000:].T
    low = S < np.median(S, axis=1)[:, None]
    tot = {}
    for nm, z in (("X_s42", arm), ("B_s42", base)):
        d0 = np.stack([(z["g_dna"] == z["q_dna"][i]).all(1) for i in range(1000)])
        tot[nm] = (d0 & low).sum(1)
        assert J["primary"]["descriptive"][nm]["total_count"] == int(tot[nm].sum())
    assert J["primary"]["n_query_used"] == 1000
    s = J["guards_from_codes"]["s10"]
    a10 = CS.s_at_k(SM.hamming(arm["q_dna"], arm["g_dna"]), S, 10)
    b10 = CS.s_at_k(SM.hamming(base["q_dna"], base["g_dna"]), S, 10)
    idx = np.random.default_rng(20261202).integers(0, 1000, (2000, 1000))
    lo, hi = np.percentile((a10 - b10)[idx].mean(1), [2.5, 97.5])
    assert abs(s["lo"] - lo) < 1e-12 and abs(s["hi"] - hi) < 1e-12 and s["met"] == (not hi < 0)


def test_primary_refuses_wrong_population_and_emb(tmp_path):
    src = os.path.join(T2OUT, "coco", "e044", "CURB_coco_s42.npz")
    z = dict(np.load(src, allow_pickle=False))
    for k in ("q_dna", "q_slot", "q_rows", "q_paths", "q_labels"):
        z[k] = z[k][::-1].copy()
    np.savez(tmp_path / "perm.npz", **z)
    with pytest.raises(Exception):
        P.main(["--dataset", "coco", "--arm", f"X_s42={tmp_path / 'perm.npz'}", "--base", f"B_s42={src}", "--out", str(tmp_path / "o.json")])
    E = dict(np.load(P.EMB))
    E["paths"] = E["paths"][::-1].copy()
    np.savez(tmp_path / "emb.npz", **E)
    rc = P.main(["--dataset", "coco", "--arm", f"X_s42={src}", "--base", f"B_s42={src}", "--emb", str(tmp_path / "emb.npz"),
                 "--out", str(tmp_path / "o2.json")])
    J = json.load(open(tmp_path / "o2.json"))
    assert rc == 1 and J["pass"] is False and "primary" not in J


def test_bootstrap_convention_is_sr_score_s():
    src = open(os.path.join(TD, "stageSR", "sr_score.py")).read()
    assert "SM.paired_bootstrap(perq_all[name][k], perq_all[a.baseline][k], n_boot=1000, seed=0)" in src
    assert (P.BOOT_N, P.BOOT_SEED) == (1000, 0)
    assert (CS.B, CS.BOOT_SEED) == (2000, 20261202)


# ------------------------------------------------------------------ guards, table items and verdict
def pair_block(S, E, J, TP):
    return {"recall": (TP / S) if S else None, "recall_support": S, "precision": (TP / E) if E else None, "precision_support": E,
            "base_rate": S / J if J else None, "base_support": J}


def fake_records(ds, arm, base, prim_met=True, prec=(100, 100), e1_tp=None, ap=(.5, .5), leg=(.7, .7), gf=(.5, .5), psh=(.8, .8),
                 s10=(-0.01, 0.01)):
    an, bn = f"{arm}_s42", f"{base}_s42"
    models = {}
    for n, tpe, a_ in ((an, prec[0], ap[0]), (bn, prec[1], ap[1])):
        pairs = {k: pair_block(200, 300, 5000, tpe if e1_tp is None else e1_tp[0 if n == an else 1]) for k in TB.OWN[ds]}
        A = {ax: {"ap": a_, "ap_n": 900} for ax in TB.A_AXES[ds] + TB.A_REPORT_ONLY[ds]}
        cov = {ax: {"coverage": .9, "queries_without_judged_gallery": 3, "judged_exclusion_rate_mean": .1} for ax in TB.A_AXES[ds]}
        models[n] = {"pairs": pairs, "A": A, "coverage": cov}
    score = {"models": models, f"bootstrap_vs_{bn}": {an: {f"A/{ax}/ap": {"n": 900} for ax in TB.A_AXES[ds]}},
             "population_check": {"same_rows_same_order": True}, "inputs": {an: {"path": "/x/a.npz", "sha256": "a"}, bn: {"path": "/x/b.npz", "sha256": "b"}}}
    near = {"pass": True, "t2": an, "base": bn, "pairs": {}}
    g = {"gf_tie_map": P.guard_point(gf[0], gf[1], .008), "p_shared_d0": P.guard_point(psh[0], psh[1], .01),
         "s10": ({"applicable": True, "lo": s10[0], "hi": s10[1], "met": bool(not s10[1] < 0)} if ds == "coco" else {"applicable": False, "met": "n/a"})}
    prim = {"pass": True, "arm": an, "base": bn, "dataset": ds, "inputs": {an: ["/x/a.npz", "a"], bn: ["/x/b.npz", "b"]},
            "primary": {"bootstrap_arm_minus_base": {"n": 10, "diff": -1.0, "lo": -2.0, "hi": (-0.5 if prim_met else 0.5)}, "met": prim_met,
                        "rule": "r", "n_query_used": 10, "n_query_excluded": 0, "descriptive": {}},
            "guards_from_codes": g, "descriptive": {an: {"P_d10_eq_0": .1, "distinct_gallery_code_rate": .5},
                                                    bn: {"P_d10_eq_0": .1, "distinct_gallery_code_rate": .5}}}
    va = {"pass": True, "values": {"legacy_in_extraction": leg[0]}}
    vb = {"pass": True, "values": {"legacy_in_extraction": leg[1]}}
    return score, near, prim, va, vb


def test_guard_items_and_boundaries():
    assert TB.item_diff(.49, .5, .01)["met"] is True                       # exactly base - .01 passes
    assert TB.item_diff(.4899, .5, .01)["met"] is False
    assert TB.item_diff(None, .5, .01)["met"] == "NA"
    assert TB.item_ratio(9 / 100, 1 / 10, .9, ((9, 100), (1, 10)))["met"] is True                  # exactly .90 x base passes (exact)
    assert TB.item_ratio(899 / 10000, 1 / 10, .9, ((899, 10000), (1, 10)))["met"] is False
    assert TB.item_ratio(.1, None, .9)["met"] == "NA"


def test_arm_items_all_met_and_each_failure():
    it = TB.arm_items("nus", "CURBRO", "CURB", *fake_records("nus", "CURBRO", "CURB"))
    assert it["dataset_met_R1"] is True and it["dataset_met_R2"] is True
    cases = {"primary": dict(prim_met=False), "own_precision": dict(prec=(90, 100)), "own_E1": dict(e1_tp=(80, 100)),
             "A_ap": dict(ap=(.48, .5)), "legacy_map": dict(leg=(.69, .7)), "gf_tie_map": dict(gf=(.49, .5)), "p_shared_d0": dict(psh=(.78, .8))}
    for k, kw in cases.items():
        it = TB.arm_items("nus", "CURBRO", "CURB", *fake_records("nus", "CURBRO", "CURB", **kw))
        assert it["dataset_met_R1"] is False and any(f.startswith(k) for f in it["failed_R1"]), (k, it["failed_R1"])


def test_na_is_not_a_pass():
    it = TB.arm_items("nus", "CURBRO", "CURB", *fake_records("nus", "CURBRO", "CURB", psh=(None, .8)))
    assert it["p_shared_d0"]["met"] == "NA" and it["dataset_met_R1"] is False
    rec = fake_records("nus", "CURBRO", "CURB")
    for n in rec[0]["models"]:
        rec[0]["models"][n]["pairs"]["slot4/scene"] = pair_block(0, 0, 5000, 0)    # unsupported axis: no shared / no equal pair
    it = TB.arm_items("nus", "CURBRO", "CURB", *rec)
    assert it["own_precision"]["slot4/scene"]["met"] == "NA" and it["own_E1"]["slot4/scene"]["met"] == "NA"
    assert it["dataset_met_R1"] is False
    rec = fake_records("coco", "CURBRO", "CURB")
    for n in rec[0]["models"]:
        rec[0]["models"][n]["A"]["L"] = {"ap": None, "ap_n": 0}
    it = TB.arm_items("coco", "CURBRO", "CURB", *rec)
    assert it["A_ap"]["L"]["met"] == "NA" and it["dataset_met_R1"] is False


def test_s10_guard_coco_only_and_flickr_readings():
    it = TB.arm_items("coco", "CURBRO", "CURB", *fake_records("coco", "CURBRO", "CURB", s10=(-0.03, -0.001)))
    assert it["s10"]["met"] is False and it["dataset_met_R1"] is False and "s10" in it["failed_R1"]
    it = TB.arm_items("coco", "CURBRO", "CURB", *fake_records("coco", "CURBRO", "CURB", s10=(-0.03, 0.0)))
    assert it["s10"]["met"] is True and it["dataset_met_R1"] is True
    it = TB.arm_items("flickr", "CURBRO", "CURB", *fake_records("flickr", "CURBRO", "CURB"))
    assert it["dataset_met_R1"] is True and it["dataset_met_R2"] is False
    assert all("provisional" in f for f in it["failed_R2"])
    it = TB.arm_items("nus", "CURBRO", "CURB", *fake_records("nus", "CURBRO", "CURB"))
    assert it["dataset_met_R1"] == it["dataset_met_R2"] is True


def test_table_refuses_mismatched_records():
    score, near, prim, va, vb = fake_records("nus", "CURBRO", "CURB")
    with pytest.raises(TB.TableError):
        TB.arm_items("nus", "CURBTSOT", "CURB", score, near, prim, va, vb)          # records of another arm
    near2 = dict(near, **{"pass": False})
    with pytest.raises(TB.TableError):
        TB.arm_items("nus", "CURBRO", "CURB", score, near2, prim, va, vb)
    with pytest.raises(TB.TableError):
        TB.arm_items("nus", "CURBRO", "CURB", score, near, prim, {"pass": False, "values": {"legacy_in_extraction": .7}}, vb)


def tables_for(base, met):
    """met[(ds, X, at)] = (R1, R2)"""
    T = {}
    for ds in V.DATASETS:
        for X, ep in V.EPOCHS[ds].items():
            T[(ds, X)] = {"base": base, "dataset": ds, "epoch": ep, "arms": {at: {"dataset_met_R1": met[(ds, X, at)][0], "failed_R1": [],
                                                                                 "dataset_met_R2": met[(ds, X, at)][1], "failed_R2": []}
                                                                            for at in V.ARM_TYPES}}
    return T


def test_verdict_two_of_three():
    base = "CURB"
    m = {(ds, X, at): (False, False) for ds in V.DATASETS for X in "PL" for at in V.ARM_TYPES}
    m[("coco", "P", "RO")] = m[("nus", "P", "RO")] = (True, True)                     # 2 of 3 -> candidate under both readings
    m[("coco", "L", "RO")] = (True, True); m[("flickr", "L", "RO")] = (True, False)    # COCO + Flickr: R1 only
    m[("nus", "P", "TSOT")] = (True, True)                                             # 1 of 3 -> not a candidate
    for ds in V.DATASETS:
        m[(ds, "L", "TSOT")] = (True, ds != "flickr")                                  # 3/3 under R1, 2/3 under R2
    v = V.judge(tables_for(base, m), base)
    A = v["arms"]
    assert A["RO"]["P"]["R1"]["seed_expansion_candidate"] and A["RO"]["P"]["R2"]["seed_expansion_candidate"]
    assert A["RO"]["L"]["R1"]["seed_expansion_candidate"] and not A["RO"]["L"]["R2"]["seed_expansion_candidate"]
    assert not A["TSOT"]["P"]["R1"]["seed_expansion_candidate"] and A["TSOT"]["P"]["R1"]["n_datasets_met"] == 1
    assert A["TSOT"]["L"]["R1"]["n_datasets_met"] == 3 and A["TSOT"]["L"]["R2"]["n_datasets_met"] == 2
    assert A["RO"]["P"]["R1"]["label"] == "seed-expansion candidate" and A["TSOT"]["P"]["R1"]["label"] == "not a seed-expansion candidate"


def test_verdict_refuses_other_base_or_missing_table(tmp_path):
    m = {(ds, X, at): (True, True) for ds in V.DATASETS for X in "PL" for at in V.ARM_TYPES}
    T = tables_for("CPDXB", m)
    with pytest.raises(ValueError):
        V.judge(T, "CURB")
    for (ds, X), t in T.items():
        if (ds, X) != ("nus", "L"):
            json.dump(t, open(tmp_path / f"RO_TABLE_CPDXB_{ds}_e{V.EPOCHS[ds][X]:03d}.json", "w"))
    assert V.main(["--tables", str(tmp_path), "--base", "CPDXB", "--out", str(tmp_path / "v.json")]) == 1
    assert not (tmp_path / "v.json").exists()


def test_table_and_verdict_whole_path_on_files(tmp_path):
    """the real ro_table.main / ro_verdict.main on record files laid out exactly as run_roscore.sh writes them"""
    base, out = "CURB", tmp_path / "out"
    fail = {("nus", 59, "RO"): dict(prim_met=False), ("flickr", 9, "TSOT"): dict(ap=(.4, .5))}
    for ds in V.DATASETS:
        for X, ep in V.EPOCHS[ds].items():
            E3 = f"e{ep:03d}"
            d = {k: out / k / base / ds / E3 for k in ("score", "near", "primary")}
            d["verify"], d["mech"] = out / "verify" / ds / E3, out / "mech" / ds / E3
            for x in d.values():
                x.mkdir(parents=True, exist_ok=True)
            for nm in (base, base + "RO", base + "TSOT"):
                json.dump({"gates_ok": True, "summary": {"pc_dep": .5}}, open(d["mech"] / f"{nm}_{ds}_s42.json", "w"))
            for at in V.ARM_TYPES:
                arm = base + at
                score, near, prim, va, vb = fake_records(ds, arm, base, **fail.get((ds, ep, at), {}))
                stem = f"{ds}_{arm}_vs_{base}_s42"
                json.dump(score, open(d["score"] / f"{stem}.json", "w"))
                json.dump(near, open(d["near"] / f"{stem}_near.json", "w"))
                json.dump(prim, open(d["primary"] / f"{stem}_primary.json", "w"))
                json.dump(va, open(d["verify"] / f"{arm}_{ds}_s42_{E3}_verify.json", "w"))
                json.dump(vb, open(d["verify"] / f"{base}_{ds}_s42_{E3}_verify.json", "w"))
            rc = TB.main(["--dataset", ds, "--epoch", str(ep), "--base", base] + sum(
                ([f"--{k}_dir", str(d[k])] for k in ("score", "near", "primary", "verify", "mech")), [])
                + ["--out", str(out / f"RO_TABLE_{base}_{ds}_{E3}.md")])
            assert rc == 0 and (out / f"RO_TABLE_{base}_{ds}_{E3}.json").exists()
    assert V.main(["--tables", str(out), "--base", base, "--out", str(out / "RO_VERDICT_CURB.json")]) == 0
    v = json.load(open(out / "RO_VERDICT_CURB.json"))
    A = v["arms"]
    assert A["RO"]["P"]["R1"]["n_datasets_met"] == 3 and A["RO"]["L"]["R1"]["n_datasets_met"] == 2      # NUS L primary not met
    assert A["RO"]["L"]["R2"]["n_datasets_met"] == 1 and not A["RO"]["L"]["R2"]["seed_expansion_candidate"]
    assert A["TSOT"]["P"]["R1"]["n_datasets_met"] == 2 and A["TSOT"]["P"]["R1"]["seed_expansion_candidate"]   # Flickr P A-layer fails
    assert A["TSOT"]["L"]["R2"]["n_datasets_met"] == 2 and A["TSOT"]["L"]["R2"]["seed_expansion_candidate"]
    assert TB.main(["--dataset", "nus", "--epoch", "9", "--base", base, "--score_dir", "x", "--near_dir", "x", "--primary_dir", "x",
                    "--verify_dir", "x", "--mech_dir", "x", "--out", str(out / "RO_TABLE_CURB_nus_e009.md")]) == 2   # refuses to overwrite


# ------------------------------------------------------------------ manifest flag rules (negative cases)
BASE_ARGS = {"free_router": "anchors", "plan_distill_target": "postmask", "routing_plan_detach_pool": "False",
             "routing_sparse_ot_gamma_per_eps": "None", "codon_input_mix": "top1", "lr": "0.001", "tag": "['b']", "date": "261129",
             "save_log_path": "/b/", "save_result_path": "/b", "save_model_state_path": "/b/"}


def write_args(p, d):
    with open(p, "w") as f:
        for k, v in d.items():
            f.write(f"{k}{'-' * max(3, 40 - len(k))}{v}\n")
    return str(p)


def arm_entry(tmp_path, base="CURB", at="RO", mutate=None, base_mutate=None):
    b = dict(BASE_ARGS)
    if base == "CPDXB":
        b["routing_plan_detach_pool"] = "True"
        del b["codon_input_mix"]
    if base_mutate:
        base_mutate(b)
    a = dict(b, tag="['a']", date="261203", save_log_path="/a/", save_result_path="/a", save_model_state_path="/a/")
    a.update({k: v for k, v in MF.flags_expected(base, at).items() if v is not None})
    if mutate:
        mutate(a)
    bp, ap_ = write_args(tmp_path / f"b_{base}_{at}.txt", b), write_args(tmp_path / f"a_{base}_{at}.txt", a)
    d = MF.args_diff(ap_, bp)
    e = {"name": "x", "base": base, "arm_type": at, "args": ap_, "flags_expected": MF.flags_expected(base, at),
         "args_diff": {"base_args": bp, "base_args_sha256": C.sha(bp), **d}}
    eb = {"name": "b", "base": base, "arm_type": "BASE", "args": bp, "flags_expected": MF.flags_expected(base, "BASE")}
    return e, eb


@pytest.mark.parametrize("base", ["CURB", "CPDXB"])
@pytest.mark.parametrize("at", ["RO", "TSOT"])
def test_flags_positive(tmp_path, base, at):
    e, eb = arm_entry(tmp_path, base, at)
    assert C.flags_problems(e) == [] and C.flags_problems(eb) == []
    assert MF.diff_ok({k: e["args_diff"][k] for k in ("added", "removed", "changed")}, base, at) == []


def test_flags_negative_cases(tmp_path):
    e, _ = arm_entry(tmp_path, "CURB", "RO", mutate=lambda a: a.update(free_router_readout="shared"))      # wrong flag
    assert any("free_router_readout" in x for x in C.flags_problems(e))
    e, _ = arm_entry(tmp_path, "CURB", "TSOT", mutate=lambda a: a.pop("free_router_readout_rank"))        # missing key
    assert any("free_router_readout_rank" in x for x in C.flags_problems(e))
    _, eb = arm_entry(tmp_path, "CURB", "RO", base_mutate=lambda b: b.update(free_router_readout="shared"))  # base with a new key
    eb["flags_expected"] = MF.flags_expected("CURB", "BASE")
    assert C.flags_problems(eb)
    e, _ = arm_entry(tmp_path, "CPDXB", "RO", mutate=lambda a: a.update(routing_plan_detach_pool="False"))  # wrong base family flag
    assert any("routing_plan_detach_pool" in x for x in C.flags_problems(e))
    e, _ = arm_entry(tmp_path, "CURB", "TSOT", mutate=lambda a: a.update(routing_sparse_ot_gamma_per_eps="200.0"))
    assert any("routing_sparse_ot_gamma_per_eps" in x for x in C.flags_problems(e))


def test_base_entry_must_expect_new_keys_absent(tmp_path):
    _, eb = arm_entry(tmp_path, "CURB", "RO", base_mutate=lambda b: b.update(free_router_readout="shared"))
    eb["flags_expected"] = dict(MF.flags_expected("CURB", "BASE"), free_router_readout="shared")   # manifest expects a new key on a base
    assert C.flags_problems(eb) == ["a base entry must expect the new keys absent"]


def test_static_refuses_wrong_own_base(tmp_path):
    def ent(name, arm, at, own=None):
        e = {"name": name, "dataset": "nus", "epoch": 9, "arm": arm, "base": "CURB", "arm_type": at, "checkpoint": str(tmp_path / name),
             "out_npz": str(tmp_path / (name + ".npz")), "mech_out": str(tmp_path / (name + ".json"))}
        e["reference"] = {"kind": "base_repro_gate"} if at == "BASE" else {"kind": "new_run", "own_base": own}
        if at != "BASE":
            e["args_diff"] = {}
        return e
    m = {"entries": [ent("CURB_nus_s42_e009", "CURB", "BASE"), ent("CURBRO_nus_s42_e009", "CURBRO", "RO", "CURB_nus_s42_e009"),
                     ent("CURBTSOT_nus_s42_e009", "CURBTSOT", "TSOT", "CPDXB_nus_s42_e009")]}
    res = C.static_check(m, {})
    msg = "own base is not an earlier base entry of the same dataset / endpoint"
    assert msg not in res["CURBRO_nus_s42_e009"] and msg in res["CURBTSOT_nus_s42_e009"]


def test_args_diff_negative_cases(tmp_path):
    e, _ = arm_entry(tmp_path, "CURB", "RO", mutate=lambda a: a.update(lr="0.002"))                        # an extra changed key
    assert any("outside the rule" in x for x in C.flags_problems(e))
    e, _ = arm_entry(tmp_path, "CURB", "RO", mutate=lambda a: a.update(extra_new_key="1"))                 # an extra added key
    assert any("added keys" in x for x in C.flags_problems(e))
    e, _ = arm_entry(tmp_path, "CURB", "RO", mutate=lambda a: a.pop("lr"))                                 # a removed key
    assert any("removed keys" in x for x in C.flags_problems(e))
    e, _ = arm_entry(tmp_path, "CURB", "TSOT", mutate=lambda a: a.update(routing_sparse_ot_gamma_per_eps="None"))  # TSOT without gamma
    assert C.flags_problems(e)
    e, _ = arm_entry(tmp_path, "CURB", "RO")
    e["args_diff"]["added"] = e["args_diff"]["added"][:-1]                                                # manifest record != files
    assert any("!= manifest" in x for x in C.flags_problems(e))


def test_manifest_and_check_rules_agree():
    for base in MF.BASES:
        for at in MF.ARM_TYPES:
            added, allowed, required = MF.diff_rule(base, at)
            a2, al2, r2 = C.diff_rule({"base": base, "arm_type": at})
            assert added == a2 and set(allowed) == al2 and set(required) == r2


REAL_MAN = os.path.join(PKG, "ro_manifest.json")


@pytest.mark.skipif(not os.path.exists(REAL_MAN), reason="manifest not built yet")
def test_real_manifest_structure():
    m = json.load(open(REAL_MAN))
    E = m["entries"]
    assert len(E) == 36 and m["schema"] == "ro_manifest/1"
    from collections import Counter
    assert Counter(e["arm_type"] for e in E) == {"BASE": 12, "RO": 12, "TSOT": 12}
    byname = {e["name"]: e for e in E}
    for e in E:
        if e["arm_type"] != "BASE":
            b = byname[e["reference"]["own_base"]]
            assert (b["dataset"], b["epoch"], b["arm"]) == (e["dataset"], e["epoch"], e["base"]) and e["arm"] == e["base"] + e["arm_type"]
            assert E.index(b) < E.index(e)
        else:
            assert e["reference"]["kind"] == "base_repro_gate" and e["arm"] == e["base"]
        assert e["epoch"] in ({"coco": 44, "nus": 9, "flickr": 9}[e["dataset"]], 59) and e["seed"] == 42
    assert len({e["out_npz"] for e in E}) == 36 and len({e["mech_out"] for e in E}) == 36


# ------------------------------------------------------------------ base reproduction gate -> NOT ESTABLISHED
def base_entry():
    return {"name": "CURB_nus_s42_e009", "epoch": 9, "dataset": "nus", "epoch_dir": "/r/261129+nuswide_setting1_x/epoch_ckpt/e009",
            "checkpoint_sha256": "c", "n_query": 1050, "n_gallery": 9450, "reference": {"kind": "base_repro_gate", "legacy_mAP_at_R": 0.5}}


def side(leg=0.5):
    return {"wrapper": {"mode": "BIOG"}, "device": "cpu", "result_dir": "/r/261129+nuswide_setting1_x/epoch_ckpt/e009", "checkpoint_sha256": "c",
            "epoch": 9, "n_query": 1050, "n_gallery": 9450, "dataset": "NUSWIDE", "legacy_mAP_at_R": leg, "imported_sources": {"/m.py": "h"}}


def test_base_gate():
    a = {"q_dna": np.zeros((2, 15), np.int8)}
    ok = C.verify(base_entry(), side(), {"compat": {"legacy_mAP_at_R": 0.5}}, {"/m.py": "h"}, a, {"q_dna": a["q_dna"].copy()})
    assert ok["pass"] is True
    b = {"q_dna": a["q_dna"].copy()}
    b["q_dna"][0, 0] = 1
    r = C.verify(base_entry(), side(), {"compat": {"legacy_mAP_at_R": 0.5}}, {"/m.py": "h"}, a, b)
    assert r["pass"] is False and r["gate"]["stored_arrays_equal"] is False
    r = C.verify(base_entry(), side(0.5 + 2e-9), {"compat": {"legacy_mAP_at_R": 0.5 + 2e-9}}, {"/m.py": "h"}, a, {"q_dna": a["q_dna"].copy()})
    assert r["pass"] is False and r["gate"]["stored_legacy_equal"] is False
    r = C.verify(base_entry(), side(), {"compat": {"legacy_mAP_at_R": 0.5}}, {"/m.py": "h"}, None, None)
    assert r["pass"] is False


RUNNER = os.path.join(PKG, "run_roscore.sh")


def fn_text(src, name, next_marker):
    i = src.index(f"{name}() {{")
    return src[i:src.index(next_marker, i)]


def stub_py(tmp_path, fail_on):
    p = tmp_path / "pystub.sh"
    p.write_text("#!/usr/bin/env bash\necho \"$*\" >> " + str(tmp_path / "calls.log") + "\n"
                 + "".join(f"case \"$*\" in *\"{f}\"*) exit 1 ;; esac\n" for f in fail_on) + "exit 0\n")
    p.chmod(0o755)
    return str(p)


@pytest.mark.parametrize("at,fail,code", [("BASE", "ro_check.py verify", 30), ("BASE", "--compat", 30), ("RO", "ro_check.py verify", 12),
                                          ("RO", "--compat", 11), ("BASE", "NONE", 0)],
                         ids=["base_verify_30", "base_compat_30", "arm_verify_12", "arm_compat_11", "base_ok_0"])
def test_runner_base_gate_failure_stops_with_30(tmp_path, at, fail, code):
    src = open(RUNNER).read()
    body = fn_text(src, "extract_one", "stream() {")
    sh = tmp_path / "h.sh"
    sh.write_text("set -u\nR=" + str(tmp_path) + "\nS=" + str(tmp_path) + "\nOUT=" + str(tmp_path / "out") + "\nMAN=m\nMAN_SHA=s\nPINSJ=p\n"
                  + "PY=" + stub_py(tmp_path, [fail]) + "\nds=nus\nbase=CURB\n" + body
                  + f"\nextract_one 0 n CURB {at} 42 9 /e {tmp_path}/out/codes/x.npz 60 8 0.5\nexit $?\n")
    r = subprocess.run(["bash", str(sh)], capture_output=True, text=True, timeout=60)
    assert r.returncode == code, (r.stdout, r.stderr)
    if code == 30:
        assert "BASE REPRODUCTION CONTROL FAILED" in r.stdout and "NOT ESTABLISHED" in r.stdout


def test_runner_failed_stream_gives_no_verdict_for_its_base(tmp_path):
    src = open(RUNNER).read()
    post = src[src.index("pids=(); names=()"):]
    out = tmp_path / "out"
    out.mkdir()
    pins = tmp_path / "pins.txt"
    (tmp_path / "f").write_text("x")
    pins.write_text(subprocess.run(["sha256sum", str(tmp_path / "f")], capture_output=True, text=True).stdout)
    sh = tmp_path / "post.sh"
    sh.write_text("set -u\nR=" + str(tmp_path) + "\nOUT=" + str(out) + "\nPINS=" + str(pins) + "\nCAP=cap\nPY=" + stub_py(tmp_path, [])
                  + "\nstream() { case \"$1_$2\" in nus_CPDXB) echo '[roscore] BASE REPRODUCTION CONTROL FAILED'; return 30 ;; *) return 0 ;; esac; }\n"
                  + post)
    r = subprocess.run(["bash", str(sh)], capture_output=True, text=True, timeout=60)
    calls = (tmp_path / "calls.log").read_text()
    assert r.returncode == 20, (r.stdout, r.stderr)
    assert "--base CURB" in calls and "--base CPDXB" not in calls
    assert "no CPDXB verdict (NOT ESTABLISHED)" in r.stdout


def test_runner_command_lines_match_t2ct():
    new, old = open(RUNNER).read(), open(os.path.join(TD, "stageT2CT", "score", "run_t2score.sh")).read()
    for frag in ('timeout --kill-after=60 "$tmo" env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" nice -n 10 \\\n'
                 '    "$PY" stageRA/postbio_score.py --mode BIOG -- "$S/sr_codes.py" --result_dir "$epd" --out "$out" > "$stem.log" 2>&1',
                 'env OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" timeout 1800 "$PY" "$S/sr_score.py" --dataset "$ds" \\',
                 'timeout --kill-after=60 2400 env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 "$PY" -I "$S/sr_score.py" \\',
                 'export CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0'):
        nf, nn, no = (" ".join(x.split()) for x in (frag, new, old))      # whitespace-normalised (indentation differs)
        assert nf in nn and nf in no, frag
    assert re.search(r'"\$PY" -I "\$R/ro_check.py" static "\$MAN" "\$MAN_SHA" "\$PINS" \|\| \{ echo .*; exit 5; \}', new)
    assert 'sha256sum -c --quiet "$PINS"; PRC=$?' in new and "[ $PRC -eq 0 ] || exit 12" in new
    lines = new.splitlines()
    for k, ln in enumerate(lines):                                   # every python call and pin check sits under its own timeout
        if ('"$PY"' in ln or "sha256sum -c" in ln) and not ln.lstrip().startswith("#"):
            assert "timeout" in ln or (k > 0 and "timeout" in lines[k - 1] and lines[k - 1].rstrip().endswith("\\")), ln


# ------------------------------------------------------------------ mechanism helpers (no checkpoint, no data)
@pytest.fixture(scope="module")
def MECH():
    return load("ro_mech")


def test_mech_agreement_kl_and_cos(MECH):
    import torch
    g = torch.Generator().manual_seed(0)
    tgt = torch.rand(3, 7, 4, generator=g)
    tgt[0, :3] = 0                                                       # zero-mass rows (sparse target)
    tgt[1, 2, 1:] = 0
    stu = torch.rand(3, 7, 4, generator=g)
    valid = tgt.sum(-1) > 0
    valid[2] = False                                                     # an image without a caption
    ag, nv = MECH.top_slot_agreement(tgt, stu, valid)
    t, s, v = tgt.numpy(), stu.numpy(), valid.numpy()
    for b in range(3):
        if v[b].sum():
            assert abs(ag[b].item() - ((t[b].argmax(-1) == s[b].argmax(-1)) & v[b]).sum() / v[b].sum()) < 1e-12
        else:
            assert np.isnan(ag[b].item())
    kl = MECH.loss_kl_rows(tgt, stu, valid).numpy()
    tn = t / np.maximum(t.sum(-1, keepdims=True), 1e-12)
    sn = s / np.maximum(s.sum(-1, keepdims=True), 1e-12)
    k = (tn * (np.log(np.maximum(tn, 1e-12)) - np.log(np.maximum(sn, 1e-12)))).sum(-1)
    assert abs(kl[0] - k[0][v[0]].mean()) < 1e-6 and np.isnan(kl[2])
    A = torch.rand(2, 4, 5, generator=g)
    pc = MECH.pair_cos_rows(A).numpy()
    a = A.double().numpy() / np.linalg.norm(A.double().numpy(), axis=-1, keepdims=True)
    ref = [np.mean([a[b, i] @ a[b, j] for i in range(4) for j in range(i + 1, 4)]) for b in range(2)]
    assert np.allclose(pc, ref, atol=1e-12)


def test_mech_hook_reads_the_unpatched_per_slot_router(MECH):
    import torch
    MS = MECH.MS
    fr = MS.FreeAnchorRouter(16, 4, readout="per_slot_lowrank", rank=4)
    assert type(fr).forward is MS.FreeAnchorRouter.forward and "forward" not in vars(fr)
    seen = []
    h = fr.register_forward_hook(lambda m, i, o: seen.append(o.detach().clone()))
    k = torch.randn(2, 9, 16)
    with torch.no_grad():
        out = fr(k, None)
    h.remove()
    assert len(seen) == 1 and torch.equal(seen[0], out)
    x = fr.norm(k)
    attn = (torch.einsum("md,bnd->bmn", fr.queries, torch.nn.functional.linear(x, fr.w_k)) / 4.0).softmax(-1)
    ref = fr.queries.unsqueeze(0) + torch.einsum("ldr,blr->bld", fr.w_o, torch.einsum("lrd,bld->blr", fr.w_c, torch.bmm(attn, x)))
    assert torch.allclose(out, ref, atol=1e-6)
    src = open(os.path.join(PKG, "ro_mech.py")).read()
    assert "fr.forward =" not in src and ".forward = " not in src                     # nothing is patched


# ------------------------------------------------------------------ audit 2026-12-03 fixes (audit_RO_TSOT_score_package_20261203.txt)
def test_verdict_r2_is_binding():
    base = "CURB"
    m = {(ds, X, at): (False, False) for ds in V.DATASETS for X in "PL" for at in V.ARM_TYPES}
    m[("coco", "P", "RO")] = (True, True); m[("flickr", "P", "RO")] = (True, False)      # COCO + Flickr(R1 only): R1 2/3, R2 1/3
    m[("coco", "L", "RO")] = m[("nus", "L", "RO")] = (True, True)                          # COCO + NUS: candidate under R2
    v = V.judge(tables_for(base, m), base)
    assert v["binding_reading"] == "R2" and V.BINDING == "R2"
    P, L = v["arms"]["RO"]["P"], v["arms"]["RO"]["L"]
    assert P["R1"]["seed_expansion_candidate"] and not P["binding"]["seed_expansion_candidate"] and P["binding"]["reading"] == "R2"
    assert L["binding"]["seed_expansion_candidate"] and L["binding"]["n_datasets_met"] == 2
    md = V.render(v)
    assert "BINDING reading: R2" in md and "VERDICT (R2, binding)" in md and "not evidence that the intervention worsened" in v["scope"]


def stream_harness(tmp_path, base_rows, arm_rows, eps="9 59", base_rc=0, arm_rc=0, eps_rc=0, fail_at="none"):
    src = open(RUNNER).read()
    check = src[src.index("check_lists() {"):src.index("extract_one() {")]
    stream = src[src.index("stream() {"):src.index("pids=(); names=()")]
    py = tmp_path / "pyeps.sh"
    py.write_text("#!/usr/bin/env bash\nif [ \"$1 $2\" = \"-I -c\" ]; then printf '%s\\n' \"$STUB_EPS\"; exit \"$STUB_EPS_RC\"; fi\nexit 0\n")
    py.chmod(0o755)
    calls = tmp_path / "calls.log"
    sh = tmp_path / "stream.sh"
    sh.write_text("set -u\nR=" + str(tmp_path) + "\nS=" + str(tmp_path) + "\nOUT=" + str(tmp_path / "out") + "\nMAN=m\nMAN_SHA=s\nPINSJ=p\nEMB=e\n"
                  + "PY=" + str(py) + "\n" + check + stream
                  + "entries() { case \"$3\" in BASE) printf '%s' \"$STUB_BASE\"; return \"$STUB_BASE_RC\" ;; ARMS) printf '%s' \"$STUB_ARMS\"; "
                    "return \"$STUB_ARMS_RC\" ;; esac; return 9; }\n"
                  + "extract_one() { echo \"$2\" >> " + str(calls) + "; [ \"$2\" = \"$STUB_FAIL_AT\" ] && return 30; return 0; }\n"
                  + "stream nus CURB\nexit $?\n")
    env = {**os.environ, "STUB_BASE": base_rows, "STUB_ARMS": arm_rows, "STUB_EPS": eps, "STUB_BASE_RC": str(base_rc),
           "STUB_ARMS_RC": str(arm_rc), "STUB_EPS_RC": str(eps_rc), "STUB_FAIL_AT": fail_at}
    r = subprocess.run(["bash", str(sh)], capture_output=True, text=True, timeout=60, env=env)
    got = calls.read_text().split() if calls.exists() else []
    return r.returncode, got, r.stdout


def rows_for(ds, base, names_eps):
    out = []
    for i, (nm, ep) in enumerate(names_eps):
        arm, at = nm.split("_")[0], ("BASE" if nm.split("_")[0] == base else nm.split("_")[0][len(base):])
        out.append("\t".join([str(i), nm, arm, at, "42", str(ep), "/e", "/o.npz", "60", "8", "-", "shared", "0", "/m.json"]))
    return "\n".join(out)


NB = [("CURB_nus_s42_e009", 9), ("CURB_nus_s42_e059", 59)]
NA = [("CURBRO_nus_s42_e009", 9), ("CURBTSOT_nus_s42_e009", 9), ("CURBRO_nus_s42_e059", 59), ("CURBTSOT_nus_s42_e059", 59)]


def test_stream_normal_order(tmp_path):
    rc, got, out = stream_harness(tmp_path, rows_for("nus", "CURB", NB), rows_for("nus", "CURB", NA))
    assert got == [n for n, _ in NB] + [n for n, _ in NA]                     # both base controls first, then the four arms
    assert rc == 13 and "codes missing" in out                                 # next step (stub writes no codes)


@pytest.mark.parametrize("case", ["base_gen_rc", "base_partial", "arms_partial", "arms_gen_rc", "arms_duplicate", "base_order",
                                  "eps_wrong", "eps_rc", "arm_wrong_epoch"])
def test_stream_bad_list_means_zero_calls(tmp_path, case):
    b, a = rows_for("nus", "CURB", NB), rows_for("nus", "CURB", NA)
    kw = {}
    if case == "base_gen_rc":
        kw = dict(base_rc=7)
    elif case == "base_partial":
        b = rows_for("nus", "CURB", NB[:1])
    elif case == "arms_partial":
        a = rows_for("nus", "CURB", NA[:3])
    elif case == "arms_gen_rc":
        kw = dict(arm_rc=124)
    elif case == "arms_duplicate":
        a = rows_for("nus", "CURB", NA[:3] + NA[2:3])
    elif case == "base_order":
        b = rows_for("nus", "CURB", NB[::-1])
    elif case == "eps_wrong":
        kw = dict(eps="9")
    elif case == "eps_rc":
        kw = dict(eps_rc=124)
    elif case == "arm_wrong_epoch":
        a = rows_for("nus", "CURB", NA[:3] + [("CURBTSOT_nus_s42_e059", 9)])
    rc, got, out = stream_harness(tmp_path, b, a, **kw)
    assert rc != 0 and got == [], (case, rc, got, out)


@pytest.mark.parametrize("fail_at,calls", [("CURB_nus_s42_e009", ["CURB_nus_s42_e009"]),
                                           ("CURB_nus_s42_e059", ["CURB_nus_s42_e009", "CURB_nus_s42_e059"])])
def test_stream_failed_base_control_means_no_arm_call(tmp_path, fail_at, calls):
    rc, got, out = stream_harness(tmp_path, rows_for("nus", "CURB", NB), rows_for("nus", "CURB", NA), fail_at=fail_at)
    assert rc == 30 and got == calls


def test_real_manifest_lists_pass_the_exact_check(tmp_path):
    src = open(RUNNER).read()
    ent = src[src.index("entries() {"):src.index("extract_one() {")]                # entries() + check_lists(), real python
    sh = tmp_path / "lists.sh"
    body = "set -u\nPY=" + PY + "\nMAN=" + REAL_MAN + "\n" + ent
    for ds in ("coco", "nus", "flickr"):
        for base in ("CURB", "CPDXB"):
            body += (f"b=$(entries {ds} {base} BASE) || exit 11\na=$(entries {ds} {base} ARMS) || exit 12\n"
                     f"e=$(timeout 120 \"$PY\" -I -c 'import json,sys; print(\" \".join(str(x) for x in json.load(open(sys.argv[1]))[\"epochs\"][sys.argv[2]]))' \"$MAN\" {ds}) || exit 13\n"
                     f"check_lists {ds} {base} \"$b\" \"$a\" \"$e\" || exit 14\necho ok {ds} {base}\n")
    sh.write_text(body + "exit 0\n")
    r = subprocess.run(["bash", str(sh)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout.count("ok ") == 6, (r.stdout, r.stderr)


def mech_tensors(seed=0):
    import torch
    g = torch.Generator().manual_seed(seed)
    A = {"deployed student anchors": torch.randn(2, 4, 8, generator=g), "teacher anchors": torch.randn(2, 4, 8, generator=g)}
    tgt = torch.rand(2, 6, 4, generator=g)
    tgt[0, :2] = 0                                                         # legitimate sparse zero target rows
    tgt[1] = 0                                                             # an image with no valid target row at all
    P = {"routing_matrix_premask": torch.rand(2, 6, 4, generator=g), "postmask target": tgt, "free_plan_premask": torch.rand(2, 6, 4, generator=g)}
    return A, P


def test_mech_positive_zero_target_rows(MECH):
    import torch
    A, P = mech_tensors()
    assert MECH.tensor_problems(A, P) == []
    tgt, stu, pre = P["postmask target"], P["free_plan_premask"], P["routing_matrix_premask"]
    valid = (tgt.sum(-1) > 0) & torch.ones(2, 1, dtype=torch.bool)
    ag_post, n_post = MECH.top_slot_agreement(tgt, stu, valid)
    ag_pre, n_pre = MECH.top_slot_agreement(pre, stu, pre.sum(-1) > 0)
    kl = MECH.loss_kl_rows(tgt, stu, valid)
    assert n_post.tolist() == [4, 0] and torch.isnan(ag_post[1]) and torch.isnan(kl[1])      # NA with its count, not a failure
    assert MECH.agreement_problems(ag_pre.clone(), ag_pre, n_pre, ag_post, n_post, kl) == []


@pytest.mark.parametrize("bad", ["nan_plan", "inf_plan", "neg_plan", "nan_anchor", "inf_anchor", "all_nan_target"])
def test_mech_invalid_numbers_are_rejected(MECH, bad):
    A, P = mech_tensors()
    if bad == "nan_plan":
        P["routing_matrix_premask"][0, 3, 1] = float("nan")
    elif bad == "inf_plan":
        P["free_plan_premask"][1, 0, 0] = float("inf")
    elif bad == "neg_plan":
        P["postmask target"][0, 4, 2] = -1e-3
    elif bad == "nan_anchor":
        A["teacher anchors"][1, 2, 0] = float("nan")
    elif bad == "inf_anchor":
        A["deployed student anchors"][0, 0, 5] = -float("inf")
    elif bad == "all_nan_target":                                           # was silently NA before the audit fix
        P["postmask target"][:] = float("nan")
    assert MECH.tensor_problems(A, P), bad


def test_mech_nonfinite_agreement_on_supported_rows_rejected(MECH):
    import torch
    n = torch.tensor([3, 0])
    ok = torch.tensor([0.5, float("nan")], dtype=torch.float64)                # NaN only on the unsupported image: fine
    assert MECH.agreement_problems(ok, ok, n, ok, n, ok) == []
    bad = torch.tensor([float("nan"), 0.0], dtype=torch.float64)               # NaN on a supported image
    assert MECH.agreement_problems(bad, ok, n, ok, n, ok) and MECH.agreement_problems(ok, ok, n, ok, n, bad)
