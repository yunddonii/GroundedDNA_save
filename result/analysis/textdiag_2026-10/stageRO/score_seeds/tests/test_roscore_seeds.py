"""Focused tests of the CPD + RO seed-expansion scoring package (stageRO/score_seeds). CPU; no arm file and no s42 result is read.
Run: GDNA_NUM_SEMANTIC_PARTS=5 CUDA_VISIBLE_DEVICES= python -m pytest -p no:cacheprovider tests/test_roscore_seeds.py --basetemp <scratch>"""
import importlib.util
import json
import os
import subprocess
import sys

import pytest

os.environ.setdefault("GDNA_NUM_SEMANTIC_PARTS", "5")
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
SEEDS_DIR = os.path.join(TD, "stageRO", "seeds")
RUNNER = os.path.join(PKG, "run_roscore_seeds.sh")
TEMPLATE = os.path.join(PKG, "RO_SEED_MANIFEST_TEMPLATE.json")
PY = sys.executable


def load(name):
    spec = importlib.util.spec_from_file_location(f"roseed_test_{name}", os.path.join(PKG, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C = load("ro_seed_check")
TB = load("ro_seed_table")
V = load("ro_seed_verdict")
SU = load("ro_seed_summary")
MF = load("ro_seed_manifest")


# ------------------------------------------------------------------ manifest template and checks
def test_template_structure_and_lineage():
    m = json.load(open(TEMPLATE))
    assert m["schema"] == "ro_seed_manifest_template/1" and len(m["entries"]) == 12 and len(m["pending_arm_entries"]) == 12
    assert {(e["dataset"], e["seed"], e["epoch"]) for e in m["entries"]} == {(d, s, ep) for d, P in (("coco", 44), ("nus", 9), ("flickr", 9))
                                                                         for s in (43, 44) for ep in (P, 59)}
    assert all(e["arm"] == "CPDXB" and e["reference"]["kind"] == "base_repro_gate" and e["reference"]["t2ct_entry"] ==
               f"CPDB_{e['dataset']}_s{e['seed']}_e{e['epoch']:03d}" for e in m["entries"])
    cm = json.load(open(os.path.join(SEEDS_DIR, "cmdgen_seeds_20261203", "RO_SEED_CMD_MANIFEST.json")))
    for c in cm["entries"]:                     # the base checkpoints the scoring re-extracts = the ones the training package pinned
        for e in [x for x in m["entries"] if x["dataset"] == c["dataset"] and x["seed"] == c["seed"]]:
            rel = f"epoch_ckpt/e{e['epoch']:03d}/model_state_dict.pth"
            assert c["base_files"][rel]["sha256"] == e["checkpoint_sha256"] and c["base_run"] == e["run_dir"]
    tags = {p["tag"] for p in m["pending_arm_entries"]}
    assert tags == {c["tag"] for c in cm["entries"]}                          # pending arms = the 6 trained cells x P, L


def test_template_check_real_and_negative():
    m = json.load(open(TEMPLATE))
    assert all(v == [] for v in C.template_check(m).values())
    bad = json.loads(json.dumps(m))
    bad["pending_arm_entries"][0]["own_base"] = bad["entries"][2]["name"]        # another seed's / endpoint's base
    bad["pending_arm_entries"][1]["flags_expected"]["free_router_readout"] = "shared"
    res = C.template_check(bad)
    assert res["pending:" + bad["pending_arm_entries"][0]["name"]] and res["pending:" + bad["pending_arm_entries"][1]["name"]]
    assert sum(bool(v) for v in res.values()) == 2


def test_static_own_base_is_seed_matched(tmp_path):
    def ent(name, arm, at, seed, own=None):
        e = {"name": name, "dataset": "nus", "seed": seed, "epoch": 9, "arm": arm, "base": "CPDXB", "arm_type": at,
             "checkpoint": str(tmp_path / name), "out_npz": str(tmp_path / (name + ".npz")), "mech_out": str(tmp_path / (name + ".json"))}
        e["reference"] = {"kind": "base_repro_gate"} if at == "BASE" else {"kind": "new_run", "own_base": own}
        if at != "BASE":
            e["args_diff"] = {}
        return e
    m = {"entries": [ent("CPDXB_nus_s43_e009", "CPDXB", "BASE", 43), ent("CPDXB_nus_s44_e009", "CPDXB", "BASE", 44),
                     ent("CPDXBRO_nus_s43_e009", "CPDXBRO", "RO", 43, "CPDXB_nus_s43_e009"),
                     ent("CPDXBRO_nus_s44_e009", "CPDXBRO", "RO", 44, "CPDXB_nus_s43_e009")]}
    res = C.static_check(m, {})
    msg = "own base is not an earlier base entry of the same dataset / seed / endpoint"
    assert msg not in res["CPDXBRO_nus_s43_e009"] and msg in res["CPDXBRO_nus_s44_e009"]


def test_full_build_refuses_before_training(tmp_path):
    with pytest.raises(SystemExit):
        MF.build(out=str(tmp_path / "out"))


# ------------------------------------------------------------------ runner stream lists (stubbed)
def stream_harness(tmp_path, base_rows, arm_rows, eps="9 59", base_rc=0, arm_rc=0, fail_at="none", seed="43"):
    src = open(RUNNER).read()
    check = src[src.index("check_lists() {"):src.index("extract_one() {")]
    stream = src[src.index("stream() {"):src.index("pids=(); names=()")]
    py = tmp_path / "pyeps.sh"
    py.write_text("#!/usr/bin/env bash\nif [ \"$1 $2\" = \"-I -c\" ]; then printf '%s\\n' \"$STUB_EPS\"; exit 0; fi\nexit 0\n")
    py.chmod(0o755)
    calls = tmp_path / "calls.log"
    sh = tmp_path / "stream.sh"
    sh.write_text("set -u\nR=" + str(tmp_path) + "\nS=" + str(tmp_path) + "\nOUT=" + str(tmp_path / "out") + "\nMAN=m\nMAN_SHA=s\nPINSJ=p\nEMB=e\n"
                  + "PY=" + str(py) + "\n" + check + stream
                  + "entries() { [ \"$4\" = \"" + seed + "\" ] || return 9; case \"$3\" in BASE) printf '%s' \"$STUB_BASE\"; return \"$STUB_BASE_RC\" ;; "
                    "ARMS) printf '%s' \"$STUB_ARMS\"; return \"$STUB_ARMS_RC\" ;; esac; return 9; }\n"
                  + "extract_one() { echo \"$2:$5\" >> " + str(calls) + "; [ \"$2\" = \"$STUB_FAIL_AT\" ] && return 30; return 0; }\n"
                  + f"stream nus {seed}\nexit $?\n")
    env = {**os.environ, "STUB_BASE": base_rows, "STUB_ARMS": arm_rows, "STUB_EPS": eps, "STUB_BASE_RC": str(base_rc),
           "STUB_ARMS_RC": str(arm_rc), "STUB_FAIL_AT": fail_at}
    r = subprocess.run(["bash", str(sh)], capture_output=True, text=True, timeout=60, env=env)
    got = calls.read_text().split() if calls.exists() else []
    return r.returncode, got, r.stdout


def rows(names_eps, seed=43):
    out = []
    for i, (nm, ep) in enumerate(names_eps):
        arm = nm.split("_")[0]
        at = "BASE" if arm == "CPDXB" else "RO"
        out.append("\t".join([str(i), nm, arm, at, str(seed), str(ep), "/e", "/o.npz", "60", "8", "-", "shared", "0", "/m.json"]))
    return "\n".join(out)


B43 = [("CPDXB_nus_s43_e009", 9), ("CPDXB_nus_s43_e059", 59)]
A43 = [("CPDXBRO_nus_s43_e009", 9), ("CPDXBRO_nus_s43_e059", 59)]


def test_seed_stream_normal_order(tmp_path):
    rc, got, out = stream_harness(tmp_path, rows(B43), rows(A43))
    assert got == [f"{n}:43" for n, _ in B43 + A43] and rc == 13 and "codes missing" in out


@pytest.mark.parametrize("case", ["other_seed_rows", "base_partial", "arms_partial", "arms_extra_tsot", "base_gen_rc", "arms_gen_rc", "eps"])
def test_seed_stream_bad_list_zero_calls(tmp_path, case):
    b, a, kw = rows(B43), rows(A43), {}
    if case == "other_seed_rows":
        a = rows([("CPDXBRO_nus_s44_e009", 9), ("CPDXBRO_nus_s44_e059", 59)], 44)
    elif case == "base_partial":
        b = rows(B43[:1])
    elif case == "arms_partial":
        a = rows(A43[:1])
    elif case == "arms_extra_tsot":
        a = rows(A43) + "\n" + rows([("CPDXBTSOT_nus_s43_e009", 9)])
    elif case == "base_gen_rc":
        kw = dict(base_rc=7)
    elif case == "arms_gen_rc":
        kw = dict(arm_rc=124)
    elif case == "eps":
        kw = dict(eps="9")
    rc, got, out = stream_harness(tmp_path, b, a, **kw)
    assert rc != 0 and got == [], (case, rc, got, out)


def test_seed_stream_failed_base_control_no_arm_call(tmp_path):
    rc, got, _ = stream_harness(tmp_path, rows(B43), rows(A43), fail_at="CPDXB_nus_s43_e059")
    assert rc == 30 and got == ["CPDXB_nus_s43_e009:43", "CPDXB_nus_s43_e059:43"]


def test_template_rows_pass_the_exact_list_check(tmp_path):
    """BASE rows from the real template through the runner's real entries(); ARMS rows built from the template's pending entries."""
    src = open(RUNNER).read()
    ent = src[src.index("entries() {"):src.index("extract_one() {")]
    m = json.load(open(TEMPLATE))
    body = "set -u\nPY=" + PY + "\nMAN=" + TEMPLATE + "\n" + ent
    for ds, P in (("coco", 44), ("nus", 9), ("flickr", 9)):
        for seed in (43, 44):
            ar = [p for p in m["pending_arm_entries"] if p["dataset"] == ds and p["seed"] == seed]
            arows = "\n".join("\t".join([str(i), p["name"], p["arm"], p["arm_type"], str(seed), str(p["epoch"])] + ["x"] * 8) for i, p in enumerate(ar))
            body += (f"b=$(entries {ds} CPDXB BASE {seed}) || exit 11\n"
                     f"check_lists {ds} CPDXB {seed} \"$b\" $'{arows.replace(chr(9), chr(92) + 't').replace(chr(10), chr(92) + 'n')}' '{P} 59' || exit 14\n"
                     f"echo ok {ds} {seed}\n")
    (tmp_path / "t.sh").write_text(body + "exit 0\n")
    r = subprocess.run(["bash", str(tmp_path / "t.sh")], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout.count("ok ") == 6, (r.stdout, r.stderr)


def test_runner_failed_seed_stream_no_verdict_no_summary(tmp_path):
    src = open(RUNNER).read()
    post = src[src.index("pids=(); names=()"):]
    out = tmp_path / "out"
    out.mkdir()
    (tmp_path / "f").write_text("x")
    pins = tmp_path / "pins.txt"
    pins.write_text(subprocess.run(["sha256sum", str(tmp_path / "f")], capture_output=True, text=True).stdout)
    stub = tmp_path / "py.sh"
    stub.write_text("#!/usr/bin/env bash\necho \"$*\" >> " + str(tmp_path / "calls.log") + "\nexit 0\n")
    stub.chmod(0o755)
    sh = tmp_path / "post.sh"
    sh.write_text("set -u\nR=" + str(tmp_path) + "\nV42=v42\nOUT=" + str(out) + "\nPINS=" + str(pins) + "\nCAP=cap\nPY=" + str(stub)
                  + "\nstream() { case \"$1_$2\" in flickr_44) return 30 ;; *) return 0 ;; esac; }\n" + post)
    r = subprocess.run(["bash", str(sh)], capture_output=True, text=True, timeout=60)
    calls = (tmp_path / "calls.log").read_text()
    assert r.returncode == 20 and "--seed 43" in calls and "--seed 44" not in calls and "ro_seed_summary.py" not in calls
    assert "no s44 verdict (NOT ESTABLISHED)" in r.stdout and "no 3-seed summary" in r.stdout


def test_runner_every_python_call_has_a_timeout():
    lines = open(RUNNER).read().splitlines()
    for k, ln in enumerate(lines):
        if ('"$PY"' in ln or "sha256sum -c" in ln) and not ln.lstrip().startswith("#"):
            assert "timeout" in ln or (k > 0 and "timeout" in lines[k - 1] and lines[k - 1].rstrip().endswith("\\")), ln


# ------------------------------------------------------------------ table / verdict / summary
def fake(ds, seed, met=True):
    an, bn = f"CPDXBRO_s{seed}", f"CPDXB_s{seed}"
    blk = {"recall": .5, "recall_support": 200, "precision": 1 / 3, "precision_support": 300, "base_rate": .04, "base_support": 5000}
    models = {n: {"pairs": {k: dict(blk) for k in TB.OWN[ds]}, "A": {ax: {"ap": .5, "ap_n": 900} for ax in TB.A_AXES[ds] + TB.A_REPORT_ONLY[ds]},
                  "coverage": {ax: {"coverage": .9, "queries_without_judged_gallery": 1, "judged_exclusion_rate_mean": .1} for ax in TB.A_AXES[ds]}}
              for n in (an, bn)}
    score = {"models": models, f"bootstrap_vs_{bn}": {an: {}}, "population_check": {"same_rows_same_order": True},
             "inputs": {an: {"path": "/x/a.npz", "sha256": "a"}, bn: {"path": "/x/b.npz", "sha256": "b"}}}
    gp = {"arm": .5, "base": .5, "diff": 0.0, "threshold": .49, "met": True}
    prim = {"pass": True, "arm": an, "base": bn, "dataset": ds, "inputs": {an: ["/x/a.npz", "a"], bn: ["/x/b.npz", "b"]},
            "primary": {"bootstrap_arm_minus_base": {"n": 5, "diff": -1, "lo": -2, "hi": -.5 if met else .5}, "met": met, "rule": "r",
                        "n_query_used": 5, "n_query_excluded": 0, "descriptive": {}},
            "guards_from_codes": {"gf_tie_map": dict(gp), "p_shared_d0": dict(gp),
                                  "s10": ({"met": True, "lo": -.1, "hi": .1} if ds == "coco" else {"applicable": False, "met": "n/a"})},
            "descriptive": {an: {"P_d10_eq_0": .1, "distinct_gallery_code_rate": .5}, bn: {"P_d10_eq_0": .1, "distinct_gallery_code_rate": .5}}}
    return score, {"pass": True, "t2": an, "base": bn, "pairs": {}}, prim, {"pass": True, "values": {"legacy_in_extraction": .7}}


def test_seed_table_and_verdict_whole_path(tmp_path):
    seed, out = 43, tmp_path / "out"
    fail = {("nus", 59)}
    for ds in V.DATASETS:
        for X, ep in V.EPOCHS[ds].items():
            E3 = f"e{ep:03d}"
            d = {k: out / k / "CPDXB" / f"s{seed}" / ds / E3 for k in ("score", "near", "primary")}
            d["verify"], d["mech"] = out / "verify" / ds / E3, out / "mech" / ds / E3
            for x in d.values():
                x.mkdir(parents=True, exist_ok=True)
            for nm in ("CPDXB", "CPDXBRO"):
                json.dump({"gates_ok": True, "summary": {}}, open(d["mech"] / f"{nm}_{ds}_s{seed}.json", "w"))
            score, near, prim, ver = fake(ds, seed, met=(ds, ep) not in fail)
            stem = f"{ds}_CPDXBRO_vs_CPDXB_s{seed}"
            json.dump(score, open(d["score"] / f"{stem}.json", "w")); json.dump(near, open(d["near"] / f"{stem}_near.json", "w"))
            json.dump(prim, open(d["primary"] / f"{stem}_primary.json", "w"))
            for nm in ("CPDXB", "CPDXBRO"):
                json.dump(ver, open(d["verify"] / f"{nm}_{ds}_s{seed}_{E3}_verify.json", "w"))
            rc = TB.main(["--dataset", ds, "--epoch", str(ep), "--base", "CPDXB", "--seed", str(seed)]
                         + sum(([f"--{k}_dir", str(d[k])] for k in ("score", "near", "primary", "verify", "mech")), [])
                         + ["--out", str(out / f"RO_TABLE_CPDXB_s{seed}_{ds}_{E3}.md")])
            assert rc == 0 and json.load(open(out / f"RO_TABLE_CPDXB_s{seed}_{ds}_{E3}.json"))["seed"] == seed
    assert V.main(["--tables", str(out), "--base", "CPDXB", "--seed", "43", "--out", str(out / "RO_VERDICT_CPDXB_s43.json")]) == 0
    v = json.load(open(out / "RO_VERDICT_CPDXB_s43.json"))
    assert v["seed"] == 43 and list(v["arms"]) == ["RO"] and v["binding_reading"] == "R2"
    assert v["arms"]["RO"]["P"]["binding"]["n_datasets_met"] == 2 and v["arms"]["RO"]["P"]["binding"]["seed_expansion_candidate"]
    assert v["arms"]["RO"]["L"]["binding"]["n_datasets_met"] == 1 and not v["arms"]["RO"]["L"]["binding"]["seed_expansion_candidate"]
    assert V.main(["--tables", str(out), "--base", "CPDXB", "--seed", "44", "--out", str(out / "v44.json")]) == 1   # no s44 tables


def test_verdict_refuses_another_seeds_table():
    T = {}
    for ds in V.DATASETS:
        for X, ep in V.EPOCHS[ds].items():
            T[(ds, X)] = {"base": "CPDXB", "dataset": ds, "epoch": ep, "seed": 44,
                          "arms": {"RO": {"dataset_met_R1": True, "failed_R1": [], "dataset_met_R2": True, "failed_R2": []}}}
    with pytest.raises(ValueError):
        V.judge(T, "CPDXB", 43)
    assert V.judge(T, "CPDXB", 44)["seed"] == 44


def vrec(seed, cand, with_seed=True):
    arms = {"RO": {X: {"datasets": {ds: {"R1": {"met": c}, "R2": {"met": c and ds != "flickr"}} for ds in V.DATASETS},
                       "R1": {"n_datasets_met": 3 if c else 0, "seed_expansion_candidate": c},
                       "R2": {"n_datasets_met": 2 if c else 0, "seed_expansion_candidate": c},
                       "binding": {"reading": "R2", "n_datasets_met": 2 if c else 0, "seed_expansion_candidate": c}}
                   for X, c in zip(("P", "L"), cand)}}
    v = {"schema": "ro_verdict/1", "base": "CPDXB", "binding_reading": "R2", "arms": arms}
    if with_seed:
        v["seed"] = seed
    return v


def test_summary_rules():
    V3 = {42: vrec(42, (True, True), with_seed=False), 43: vrec(43, (True, False)), 44: vrec(44, (False, False))}
    for rule in ("UNDESIGNATED", "PERSEED", "3of3", "2of3"):
        s = SU.summarise(V3, rule)
        P, L = s["endpoints"]["P"], s["endpoints"]["L"]
        assert P["n_seeds_candidate_binding"] == 2 and L["n_seeds_candidate_binding"] == 1
        assert P["rule_readings"]["2of3"]["met"] and not P["rule_readings"]["3of3"]["met"] and not L["rule_readings"]["2of3"]["met"]
        if rule in ("UNDESIGNATED", "PERSEED"):
            assert "per-seed reading only" in P["headline"]
        else:
            assert P["headline"].startswith(f"3-seed summary ({rule}")
            assert (": not met" in P["headline"]) == (rule == "3of3") and (": met" in P["headline"]) == (rule == "2of3")
    assert SU.BINDING_SUMMARY == "3of3"                                     # (f6) designated by supervision before any seed value


def test_summary_refuses_wrong_inputs():
    good = {42: vrec(42, (True, True), with_seed=False), 43: vrec(43, (True, True)), 44: vrec(44, (True, True))}
    with pytest.raises(ValueError):
        SU.summarise({**good, 43: vrec(44, (True, True))})                   # s43 slot holds the s44 verdict
    bad = json.loads(json.dumps(good[44])); bad["binding_reading"] = "R1"
    with pytest.raises(ValueError):
        SU.summarise({**good, 44: bad})
    with pytest.raises(ValueError):
        SU.summarise({42: good[42], 43: good[43]})
    with pytest.raises(ValueError):
        SU.summarise(good, "best_seed")


def test_summary_binding_rule_is_3of3():
    """(f6) the designated rule: 3of3 = each of s42 / s43 / s44 is a candidate under the binding R2 reading at the same endpoint; the
    2of3 reading and R1 stay descriptive. The default summarise() and the PIN builder's parse both see 3of3."""
    import ast
    assert SU.BINDING_SUMMARY == "3of3"
    rule = [n.value.value for n in ast.parse(open(os.path.join(PKG, "ro_seed_summary.py")).read()).body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "BINDING_SUMMARY"]
    assert rule == ["3of3"]
    two = {42: vrec(42, (True, True), with_seed=False), 43: vrec(43, (True, True)), 44: vrec(44, (False, True))}
    s = SU.summarise(two)
    assert s["binding_summary_rule"] == "3of3"
    assert s["endpoints"]["L"]["headline"].startswith("3-seed summary (3of3") and ": met" in s["endpoints"]["L"]["headline"]
    assert ": not met" in s["endpoints"]["P"]["headline"] and s["endpoints"]["P"]["rule_readings"]["2of3"]["met"]   # 2of3 descriptive only
    assert all("R1_sensitivity_only" in v for v in s["endpoints"]["P"]["per_seed"].values())


def _pin_builder(monkeypatch, tmp_path, rule=None, seeds=None):
    """the real PIN builder with its own output directory in tmp (nothing can be written into the package)"""
    MP = load("make_roscore_seed_pins")
    r = tmp_path / "R"
    r.mkdir()
    src = open(os.path.join(PKG, "ro_seed_summary.py")).read()
    if rule is not None:
        src = src.replace('BINDING_SUMMARY = "3of3"', f'BINDING_SUMMARY = "{rule}"', 1)
    (r / "ro_seed_summary.py").write_text(src)
    monkeypatch.setattr(MP, "R", str(r))
    monkeypatch.setattr(MP, "V42", str(tmp_path / "no_such_s42_verdict.json"))
    if seeds is not None:
        monkeypatch.setattr(MP, "SEEDS_DIR", seeds)
    return MP, r


def test_pins_refuse_while_summary_rule_undesignated(monkeypatch, tmp_path, capsys):
    MP, r = _pin_builder(monkeypatch, tmp_path, rule="UNDESIGNATED")
    assert MP.main() == 1 and "not designated" in capsys.readouterr().err
    assert sorted(os.listdir(r)) == ["ro_seed_summary.py"]


def test_pins_refuse_without_training_completion_real_tree(capsys):
    """(f6) the real builder on the real tree: the rule is designated, but no completion record exists -> refused, nothing written"""
    MP = load("make_roscore_seed_pins")
    assert not os.path.exists(os.path.join(PKG, "PINS_ROSCORE_SEEDS.txt"))
    assert not os.path.exists(os.path.join(SEEDS_DIR, "completion"))
    assert MP.main() == 1 and "training completion NOT ESTABLISHED" in capsys.readouterr().err
    assert not os.path.exists(os.path.join(PKG, "PINS_ROSCORE_SEEDS.txt")) and not os.path.exists(os.path.join(PKG, "PINS_ROSCORE_SEEDS.json"))


def _fixture_with_record(tmp_path, MP):
    spec = importlib.util.spec_from_file_location("roseed_completion_fixture_sc", os.path.join(os.path.dirname(PKG), "seeds", "tests",
                                                                                             "completion_fixture.py"))
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    seeds = F.build(str(tmp_path / "fx"), "70,71")
    SC = MP.load_completion()                                                 # the checker the PIN builder itself uses
    assert SC.main(["write", "--seeds-dir", seeds]) == 0
    return seeds, SC, F


@pytest.mark.parametrize("case", ["complete", "evidence_edited", "lane_failed"])
def test_pins_completion_gate_and_section(monkeypatch, tmp_path, capsys, case):
    """(f6) the builder runs the shared completion check BEFORE pinning: a COMPLETE fixture passes it (and the builder stops later at the
    missing s42 verdict, writing nothing); edited evidence or a failed lane is refused as NOT ESTABLISHED. The section it pins has the
    format run_roscore_seeds.sh's verify line reads."""
    MP0 = load("make_roscore_seed_pins")
    seeds, SC, F = _fixture_with_record(tmp_path, MP0)
    MP, r = _pin_builder(monkeypatch, tmp_path, seeds=seeds)
    if case == "complete":
        sec = MP.completion_section(seeds)
        rec_p = SC.record_path(seeds)
        assert sec == {"record": [rec_p, SC.sha(rec_p)], "evidence": json.load(open(rec_p))["evidence"], "checker": [MP.SC_PATH, SC.sha(MP.SC_PATH)]}
        assert len(sec["evidence"]) == 9 and all(p.startswith(seeds) for p in sec["evidence"])
        assert MP.main() == 1 and "s42 verdict does not exist" in capsys.readouterr().err   # past the completion gate
    else:
        if case == "evidence_edited":
            p = os.path.join(seeds, "lanes", "seedlane0.status")
            txt = open(p).read()
            open(p, "w").write(txt.replace("2026-", "2027-", 1))
        else:
            p = os.path.join(seeds, "lanes", "seedlane1.status")
            L = open(p).read().splitlines()
            open(p, "w").write("\n".join(L[:-1]) + "\n")
        assert MP.main() == 1 and "training completion NOT ESTABLISHED" in capsys.readouterr().err
    assert sorted(os.listdir(r)) == ["ro_seed_summary.py"]
