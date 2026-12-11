"""(2026-11-29, supervision 55 CURB-PIN-VERIFY-EXIT) tests for make_t2ct_curb_pins.sh on a SYNTHETIC tree in tmp_path. The builder is run
as a COPY whose root lines (T= / TD= / HF= / CD= / APPLIED=) point into tmp_path; a sha256sum wrapper first on PATH calls the real
sha256sum and, only when asked by a fixture flag, changes one listed file right AFTER the hashing call (so hashing succeeds and only the
content verification of the new list fails). No real file, real PIN or real result is read or written."""
import json
import os
import shutil
import subprocess

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILDER = os.path.join(HERE, "make_t2ct_curb_pins.sh")
REAL_SHA = shutil.which("sha256sum")
CMD_TAGS = ([f"stageV6/cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s{s}.cmd" for s in (42, 43, 44)]
            + [f"stageV6/cmds_v6f/td1_{d}_V6fK64apG0PS_N9_s{s}.cmd" for d in ("nus", "flickr") for s in (42, 43, 44)]
            + [f"stageTCX/cmds/td1_{x}CPDXB_N59_s{s}.cmd" for x in ("coco_V6c1fK64apG0PSLT10W15", "nus_V6fK64apG0PS", "flickr_V6fK64apG0PS")
               for s in (42, 43, 44)]
            + ["stageV8/cmds/td1_coco_V6c1fK64apG0PSLT10W15CPD_N44_s42.cmd", "stageV8/cmds/td1_nus_V6fK64apG0PSCPD_N9_s42.cmd",
               "stageV8/cmds/td1_flickr_V6fK64apG0PSCPD_N9_s42.cmd"])
OWN = ["gen_t2ct.py", "check_t2ct_gnest.py", "run_t2ct_curb.sh", "make_t2ct_curb_pins.sh", "build_t2ct_manifests.py", "run_curb_mutants.py",
       "mutants_curb_run2.json", "tests/test_t2ct_curb.py", "PREREGISTRATION_T2CT.md", "PREREGISTRATION_T2CT_AMEND1.md",
       "PREREGISTRATION_T2CT_AMEND2.md", "tmux_local_run.sh", "tests/test_tmux_local_run.py", "INCIDENT_disk_full_20261129.txt",
       "tests/test_t2ct_curb_pins.py", "tests/test_t2ct_curb_supp_df.py", "run_curb_supp_df.py", "supp_df_curb_20261129.json",
       "tests/test_t2ct_curb_supp_gpu.py", "run_curb_supp_gpu.py", "supp_gpu_curb_20261129.json", "supp_gpu_curb_20261129_v2.json",
       "pre_0d_review/c.txt",
       "out/gate1/GATE1_OK.json", "out/gate1/PINS_at_start.txt", "pre_4e_review/a.txt", "pre_55_review/b.txt"]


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
    for f in OWN:
        _w(str(T / f), f"own {f}\n")
    for i in range(29):
        _w(str(T / "cmds" / f"c{i:02d}.cmd"), f"python x {i}\n")
    for x in ("t2ct_gate1_20261129.cmd", "t2ct_gate1_20261129.log", "t2ct_gate1_20261129.status", "t2ct_curb_mutants_run2_20261129.status",
              "t2ct_curb_supp_df_20261129.log"):
        _w(str(TD / "stageV8" / "r7_checks" / "tmux" / x), x + "\n")
    for c in CMD_TAGS:
        _w(str(TD / c), c + "\n")
    ents = []
    for i in range(9):
        a = _w(str(root / "refs" / f"r{i}" / "args.txt"), f"ref {i}\n")
        src = _w(str(root / "xb" / f"x{i}.txt"), f"xb {i}\n")
        ents.append({"files": {"args.txt": {"path": a}}, "expected_new_keys_source": {"path": src}})
    json.dump({"version": 2, "complete": True, "entries": ents}, open(_w(str(T / "manifests" / "GNEST_REF_MANIFEST_v2.json")), "w"))
    _w(str(T / "manifests" / "GNEST_REF_MANIFEST.json"), "{}\n")
    _w(str(T / "manifests" / "GREUSE_MANIFEST.json"), "{}\n")
    for d in ("mscoco_clip_tokens_s1_v6c1f", "nuswide_clip_tokens_s1_v6f", "flickr25k_clip_tokens_s1_v6f"):
        _w(str(CD / d / "meta.json"), d + "\n")
        _w(str(CD / d / "visual_tokens.f16.npy"), "big\n")
    _w(str(HF / "config.json"), "{}\n")
    _w(str(HF / "pytorch_model.bin"), "bin\n")
    BIN, FIX = root / "bin", root / "FIX"
    BIN.mkdir(), FIX.mkdir()
    target = T / "gen_t2ct.py"
    _stub(BIN / "sha256sum", f'''{REAL_SHA} "$@"; rc=$?
case " $* " in *" -c "*) ;; *) if [ -e {FIX}/mutate_after_hash ] && [ ! -e {FIX}/mutated ]; then echo "# changed" >> {target}; touch {FIX}/mutated; fi ;; esac
exit $rc
''')
    return {"root": root, "T": T, "TD": TD, "CD": CD, "HF": HF, "APPLIED": APPLIED, "BIN": BIN, "FIX": FIX, "srcs": srcs}


def builder_copy(tree, src=BUILDER):
    """Copy of the builder with its root lines pointed into tmp_path (each override must apply exactly once)."""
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


def run(tree, b):
    env = {**os.environ, "PATH": f"{tree['BIN']}:{os.environ['PATH']}"}
    r = subprocess.run(["bash", str(b)], capture_output=True, text=True, timeout=300, env=env)
    return r.returncode, r.stdout + r.stderr


def pin(tree):
    return tree["T"] / "PINS_T2CT_CURB.txt"


def test_builder_issues_a_verified_pin(tree):
    rc, out = run(tree, builder_copy(tree))
    assert rc == 0 and "PINS_OK" in out, out[-2000:]
    p = pin(tree)
    assert p.exists() and not (tree["T"] / "PINS_T2CT_CURB.txt.tmp").exists()
    assert subprocess.run([REAL_SHA, "-c", "--quiet", str(p)]).returncode == 0
    listed = [ln.split(None, 1)[1] for ln in p.read_text().splitlines()]
    assert len(listed) == len(set(listed)) == 110 + 7 + len(CMD_TAGS) + 9 * 2 + 3 + 2 + len(OWN) - 2 + 29 + 3 + 2   # + 2 supplement tmux records
    assert not any(x.endswith("visual_tokens.f16.npy") for x in listed)
    assert str(tree["T"] / "tests" / "test_t2ct_curb_pins.py") in listed and str(tree["T"] / "pre_55_review" / "b.txt") in listed


def test_builder_content_verify_failure_issues_nothing(tree):
    (tree["FIX"] / "mutate_after_hash").write_text("1")
    rc, out = run(tree, builder_copy(tree))
    assert (tree["FIX"] / "mutated").exists(), "fixture: the listed file was not changed (the test would be vacuous)"
    assert rc != 0 and "PINS_OK" not in out and "does not verify; not issued" in out, out[-2000:]
    assert not pin(tree).exists() and not (tree["T"] / "PINS_T2CT_CURB.txt.tmp").exists()


def test_builder_refuses_an_existing_pin(tree):
    pin(tree).write_text("old\n")
    rc, out = run(tree, builder_copy(tree))
    assert rc != 0 and "PINS_OK" not in out and pin(tree).read_text() == "old\n", out[-1000:]


def test_builder_refuses_when_the_gate1_pin_no_longer_verifies(tree):
    with open(tree["srcs"][5], "a") as f:
        f.write("# edit\n")
    rc, out = run(tree, builder_copy(tree))
    assert rc != 0 and "gate-1 PIN no longer verifies" in out and not pin(tree).exists(), out[-1000:]


def test_builder_refuses_a_missing_listed_file(tree):
    os.unlink(tree["HF"] / "config.json")
    rc, out = run(tree, builder_copy(tree))
    assert rc != 0 and "PINS_OK" not in out and not pin(tree).exists(), out[-1000:]
