"""(2026-11-29, T2CT T2 cells) tests for make_t2ct_t2_pins.sh on a SYNTHETIC tree in tmp_path (adapted from tests/test_t2ct_curb_pins.py).
The builder is run as a COPY whose root lines (T= / TD= / HF= / CD= / APPLIED=) point into tmp_path; a sha256sum wrapper first on PATH
calls the real sha256sum and, only when asked by a fixture flag, changes one listed file right AFTER the hashing call (so hashing succeeds
and only the content verification of the new list fails). No real file, real PIN or real result is read or written."""
import json
import os
import shutil
import subprocess

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILDER = os.path.join(HERE, "make_t2ct_t2_pins.sh")
REAL_SHA = shutil.which("sha256sum")
CMD_TAGS = ([f"stageV6/cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s{s}.cmd" for s in (42, 43, 44)]
            + [f"stageV6/cmds_v6f/td1_{d}_V6fK64apG0PS_N9_s{s}.cmd" for d in ("nus", "flickr") for s in (42, 43, 44)]
            + [f"stageTCX/cmds/td1_{x}CPDXB_N59_s{s}.cmd" for x in ("coco_V6c1fK64apG0PSLT10W15", "nus_V6fK64apG0PS", "flickr_V6fK64apG0PS")
               for s in (42, 43, 44)]
            + ["stageV8/cmds/td1_coco_V6c1fK64apG0PSLT10W15CPD_N44_s42.cmd", "stageV8/cmds/td1_nus_V6fK64apG0PSCPD_N9_s42.cmd",
               "stageV8/cmds/td1_flickr_V6fK64apG0PSCPD_N9_s42.cmd"])
EXPLICIT = ["gen_t2ct.py", "check_t2ct_gnest.py", "check_t2ct_t2.py", "run_t2ct_t2.sh", "run_t2ct_curb.sh", "make_t2ct_t2_pins.sh",
            "build_t2_base_manifest.py", "run_t2_mutants.py", "tests/test_t2ct_t2.py", "tests/test_t2ct_t2_pins.py", "run_t2_pin_builder_mutants.py",
            "run_t2_focus3.py", "t2_closure_check.py", "mutants_t2_run1.json", "mutants_t2_focus3_20261130.json", "PREREGISTRATION_T2CT.md",
            "PREREGISTRATION_T2CT_AMEND1.md", "PREREGISTRATION_T2CT_AMEND2.md", "tmux_local_run.sh", "tests/test_tmux_local_run.py"]
GATE1_EV = ["out/gate1/GATE1_OK.json", "out/gate1/PINS_at_start.txt"]
LS_RECORDS = ["mutants_t2_pin_builder_20261129.txt", "mutants_t2_pin_builder_20261129_v2.txt", "pre_t2_run2/test_t2ct_t2_run1_aab644ed.py"]
OPTIONAL_T = ["mutants_t2_run2_CANCELLED_20261130.txt"]               # the cancelled run 2: listed when present, never required
CURB_EV = ["out/curb/CURB_OK.json", "out/curb/gnest_gate.json", "out/curb/gnest_preflight.json", "out/curb/PINS_at_start.txt"]
TMUX = ["t2ct_gate1_20261129.cmd", "t2ct_gate1_20261129.log", "t2ct_gate1_20261129.status", "t2ct_curb_20261129.cmd",
        "t2ct_curb_20261129.log", "t2ct_curb_20261129.status"]
T2_TMUX = ["t2ct_t2_mutants_run1_20261129.cmd", "t2ct_t2_mutants_run1_20261129.log", "t2ct_t2_mutants_run1_20261129.status",
           "t2ct_t2_focus3_20261130.cmd", "t2ct_t2_focus3_20261130.log", "t2ct_t2_focus3_20261130.status"]
OPTIONAL_TMUX = ["t2ct_t2_mutants_run2_20261129.cmd", "t2ct_t2_mutants_run2_20261129.log", "t2ct_t2_mutants_run2_20261129.status"]


def _w(p, txt="x\n"):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w").write(txt)
    return p


def _stub(p, body):
    p.write_text("#!/usr/bin/env bash\n" + body)
    p.chmod(0o755)


@pytest.fixture
def tree(tmp_path):
    root = tmp_path
    T, TD, CD, HF = root / "T", root / "TD", root / "CD", root / "HF"
    APPLIED = _w(str(root / "EV" / "POST_APPLY_SHA256.txt"), "abc  config.py\n")
    srcs = [_w(str(root / "src" / f"m{i:03d}.py"), f"x = {i}\n") for i in range(110)]
    _w(str(T / "PINS_T2CT_GATE1.txt"), "")
    subprocess.run([REAL_SHA] + srcs, stdout=open(T / "PINS_T2CT_GATE1.txt", "w"), check=True)
    curb_srcs = [_w(str(root / "curbsrc" / f"c{i}.txt"), f"c {i}\n") for i in range(3)]
    subprocess.run([REAL_SHA] + curb_srcs, stdout=open(_w(str(T / "PINS_T2CT_CURB.txt"), ""), "w"), check=True)
    for f in EXPLICIT + GATE1_EV + LS_RECORDS + OPTIONAL_T + CURB_EV:
        _w(str(T / f), f"own {f}\n")
    for i in range(29):
        _w(str(T / "cmds" / f"c{i:02d}.cmd"), f"python x {i}\n")
    for x in TMUX + T2_TMUX + OPTIONAL_TMUX:
        _w(str(TD / "stageV8" / "r7_checks" / "tmux" / x), x + "\n")
    for c in CMD_TAGS:
        _w(str(TD / c), c + "\n")
    for arm in ("CURT2", "CPDT2"):
        rec = _w(str(root / "rec" / arm / ("CURB_OK.json" if arm == "CURT2" else "GREUSE_MANIFEST.json")), "{}\n")
        ents = []
        for i in range(9):
            a = _w(str(root / "bases" / arm / f"b{i}" / "args.txt"), f"{arm} base {i}\n")
            lg = _w(str(root / "bases" / arm / f"b{i}" / "log.csv"), f"epoch\n{i}\n")
            ents.append({"arm": arm, "files": {"args.txt": {"path": a}, "log.csv": {"path": lg}}})
        json.dump({"version": 1, "complete": True, "arm": arm, "base_record": [rec, "x"], "entries": ents},
                  open(_w(str(T / "manifests" / f"T2_BASE_MANIFEST_{arm}.json")), "w"))
    for f in ("GNEST_REF_MANIFEST.json", "GNEST_REF_MANIFEST_v2.json", "GREUSE_MANIFEST.json"):
        _w(str(T / "manifests" / f), "{}\n")
    for d in ("mscoco_clip_tokens_s1_v6c1f", "nuswide_clip_tokens_s1_v6f", "flickr25k_clip_tokens_s1_v6f"):
        _w(str(CD / d / "meta.json"), d + "\n")
        _w(str(CD / d / "visual_tokens.f16.npy"), "big\n")
    _w(str(HF / "config.json"), "{}\n")
    _w(str(HF / "pytorch_model.bin"), "bin\n")
    BIN, FIX = root / "bin", root / "FIX"
    BIN.mkdir(), FIX.mkdir()
    target = T / "gen_t2ct.py"
    _stub(BIN / "sha256sum", f'''{REAL_SHA} "$@"; rc=$?
case " $* " in *" -c "*) ;; *) if [ -e {FIX}/mutate_after_hash ] && [ ! -e {FIX}/mutated ]; then echo "# changed" >> {target}; touch {FIX}/mutated; fi
  if [ -e {FIX}/race_pin ]; then r=$(cat {FIX}/race_pin); [ -e "$r" ] || echo racer > "$r"; fi ;; esac
exit $rc
''')
    return {"root": root, "T": T, "TD": TD, "CD": CD, "HF": HF, "APPLIED": APPLIED, "BIN": BIN, "FIX": FIX, "srcs": srcs, "curb_srcs": curb_srcs}


def builder_copy(tree, src=BUILDER):
    t = tree
    lines, seen = [], {}
    ov = {"T=": f"T={t['T']}", "TD=": f"TD={t['TD']}", "HF=": f"HF={t['HF']}", "CD=": f"CD={t['CD']}", "APPLIED=": f"APPLIED={t['APPLIED']}"}
    for ln in open(src).read().splitlines():
        for k, v in ov.items():
            if ln.startswith(k):
                ln, seen[k] = v, seen.get(k, 0) + 1
        lines.append(ln)
    assert seen == {k: 1 for k in ov}, seen
    txt = "\n".join(lines) + "\n"
    assert "/home/yschoi/gdna_textdiag" not in txt and "/home/yschoi/gdna_bb_dev" not in txt and "/home/yschoi/gdna_cache_dense" not in txt
    p = t["root"] / "builder.sh"
    p.write_text(txt)
    return p


def run(tree, b, arm):
    env = {**os.environ, "PATH": f"{tree['BIN']}:{os.environ['PATH']}"}
    r = subprocess.run(["bash", str(b)] + ([arm] if arm else []), capture_output=True, text=True, timeout=300, env=env)
    return r.returncode, r.stdout + r.stderr


def pin(tree, arm):
    return tree["T"] / f"PINS_T2CT_{arm}.txt"


@pytest.mark.parametrize("arm", ["CURT2", "CPDT2"])
def test_builder_issues_a_verified_pin(tree, arm):
    rc, out = run(tree, builder_copy(tree), arm)
    assert rc == 0 and "PINS_OK" in out, out[-2000:]
    p = pin(tree, arm)
    assert p.exists() and not (tree["T"] / f"PINS_T2CT_{arm}.txt.tmp").exists()
    assert subprocess.run([REAL_SHA, "-c", "--quiet", str(p)]).returncode == 0
    listed = [ln.split(None, 1)[1] for ln in p.read_text().splitlines()]
    curb = 4 + 1 + 3 if arm == "CURT2" else 0                        # CUR-B evidence + its PIN + its tmux records
    assert len(listed) == len(set(listed)) == 110 + 7 + curb + len(CMD_TAGS) + 1 + 9 * 2 + 3 + 2 + len(EXPLICIT) + 29 + 5 + len(LS_RECORDS) \
        + len(T2_TMUX) + len(OPTIONAL_T) + len(OPTIONAL_TMUX)
    assert not any(x.endswith("visual_tokens.f16.npy") for x in listed)
    assert (str(tree["T"] / "out" / "curb" / "CURB_OK.json") in listed) == (arm == "CURT2")
    other = "CPDT2" if arm == "CURT2" else "CURT2"
    assert not any(f"/bases/{other}/" in x for x in listed) and sum(f"/bases/{arm}/" in x for x in listed) == 18
    assert not pin(tree, other).exists()


def test_builder_does_not_require_the_cancelled_run2_records(tree):
    """(supervision 25) the cancelled battery run 2 is never a dependency: without its records the PIN is issued, without those 4 lines."""
    for f in OPTIONAL_T:
        os.unlink(tree["T"] / f)
    for x in OPTIONAL_TMUX:
        os.unlink(tree["TD"] / "stageV8" / "r7_checks" / "tmux" / x)
    rc, out = run(tree, builder_copy(tree), "CURT2")
    assert rc == 0 and "PINS_OK" in out, out[-1500:]
    listed = [ln.split(None, 1)[1] for ln in pin(tree, "CURT2").read_text().splitlines()]
    assert not any("mutants_t2_run2_CANCELLED" in x or "t2ct_t2_mutants_run2_" in x for x in listed)
    assert any(x.endswith("t2ct_t2_focus3_20261130.status") for x in listed) and any(x.endswith("pre_t2_run2/test_t2ct_t2_run1_aab644ed.py") for x in listed)


def test_builder_refuses_without_the_adopted_focus_record(tree):
    os.unlink(tree["T"] / "mutants_t2_focus3_20261130.json")
    rc, out = run(tree, builder_copy(tree), "CURT2")
    assert rc != 0 and "PINS_OK" not in out and not pin(tree, "CURT2").exists(), out[-1000:]


def test_builder_content_verify_failure_issues_nothing(tree):
    (tree["FIX"] / "mutate_after_hash").write_text("1")
    rc, out = run(tree, builder_copy(tree), "CURT2")
    assert (tree["FIX"] / "mutated").exists(), "fixture: the listed file was not changed (the test would be vacuous)"
    assert rc != 0 and "PINS_OK" not in out and "does not verify; not issued" in out, out[-2000:]
    assert not pin(tree, "CURT2").exists() and not (tree["T"] / "PINS_T2CT_CURT2.txt.tmp").exists()


def test_builder_refuses_an_existing_pin(tree):
    pin(tree, "CPDT2").write_text("old\n")
    rc, out = run(tree, builder_copy(tree), "CPDT2")
    assert rc != 0 and "PINS_OK" not in out and pin(tree, "CPDT2").read_text() == "old\n", out[-1000:]


def test_builder_never_overwrites_a_pin_that_appears_during_the_build(tree):
    """A PIN file created after the start check (here: during the hashing call) is refused by the exclusive link and kept as it is."""
    p = pin(tree, "CURT2")
    (tree["FIX"] / "race_pin").write_text(str(p))
    rc, out = run(tree, builder_copy(tree), "CURT2")
    assert p.read_text() == "racer\n", "fixture: the racing PIN was not created or was overwritten"
    assert rc != 0 and "PINS_OK" not in out and "not overwritten, not issued" in out, out[-1000:]
    assert not (tree["T"] / "PINS_T2CT_CURT2.txt.tmp").exists()


def test_builder_refuses_when_the_gate1_pin_no_longer_verifies(tree):
    with open(tree["srcs"][5], "a") as f:
        f.write("# edit\n")
    rc, out = run(tree, builder_copy(tree), "CPDT2")
    assert rc != 0 and "gate-1 PIN no longer verifies" in out and not pin(tree, "CPDT2").exists(), out[-1000:]


def test_builder_curt2_needs_the_curb_pin_cpdt2_does_not(tree):
    with open(tree["curb_srcs"][1], "a") as f:
        f.write("# edit\n")
    rc, out = run(tree, builder_copy(tree), "CURT2")
    assert rc != 0 and "CUR-B PIN no longer verifies" in out and not pin(tree, "CURT2").exists(), out[-1000:]
    rc, out = run(tree, builder_copy(tree), "CPDT2")
    assert rc == 0 and "PINS_OK" in out, out[-1000:]


def test_builder_refuses_a_missing_listed_file(tree):
    os.unlink(tree["HF"] / "config.json")
    rc, out = run(tree, builder_copy(tree), "CURT2")
    assert rc != 0 and "PINS_OK" not in out and not pin(tree, "CURT2").exists(), out[-1000:]


def test_builder_refuses_a_manifest_of_the_other_arm(tree):
    p = tree["T"] / "manifests" / "T2_BASE_MANIFEST_CPDT2.json"
    m = json.load(open(p))
    m["arm"] = "CURT2"
    json.dump(m, open(p, "w"))
    rc, out = run(tree, builder_copy(tree), "CPDT2")
    assert rc != 0 and "PINS_OK" not in out and not pin(tree, "CPDT2").exists(), out[-1000:]


@pytest.mark.parametrize("arm", [None, "CURB", "curt2"])
def test_builder_usage(tree, arm):
    rc, out = run(tree, builder_copy(tree), arm)
    assert rc == 2 and "usage" in out and not pin(tree, "CURT2").exists() and not pin(tree, "CPDT2").exists(), out[-500:]
