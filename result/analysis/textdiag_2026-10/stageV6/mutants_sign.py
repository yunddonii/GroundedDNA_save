"""Sandboxed mutant battery for the args.txt minus-sign repair (2026-10-27; dna_utils/args_txt_sign.py and its two readers; never touches
the worktree): harness of mutants_ab.py; each mutant disables one whole condition or one predicate and must make tests/test_args_txt_sign.py
fail with the declared test name. Not mutated (equivalent by construction): the `v < 0` filter in negative_values (a positive t can only be
matched by a parsed value of -t, which the dash-padded args.txt never yields) and the bool exclusions (no bool equals the absolute value of a
negative number other than via 1/-1 ints, and config.pt stores bools as bool)."""
import hashlib, json, os, shutil, subprocess, sys

WT = "/home/yschoi/gdna_textdiag"
SB = "/tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/sign_mutants/tree"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mutants_sign.json")
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"; TEST = ["tests/test_args_txt_sign.py"]
BC = "result/analysis/textdiag_2026-10/build_cmd.py"
FILES = ("dna_utils/args_txt_sign.py", "scripts/regen_viz_routing.py", "scripts/slot_role_probe.py", BC, "tests/test_args_txt_sign.py", "config.py")
MUTANTS = [
    ("S1 regen parser: repair never applied", "scripts/regen_viz_routing.py",
     "    for _k, _v in _mod.repair(vars(ns), path).items():",
     "    for _k, _v in {}.items():",
     "test_parser_restores_negatives_from_config_pt"),
    ("S2 build_cmd: repair never applied", BC,
     "    recorded = _mod.repair(recorded, args_txt)",
     "    recorded = recorded",
     "test_build_cmd_no_longer_freezes_the_codebook"),
    ("S3 epoch_ckpt copy cannot borrow the run config", "dna_utils/args_txt_sign.py",
     "    for cand in (d, os.path.dirname(os.path.dirname(d))):",
     "    for cand in (d,):",
     "test_epoch_checkpoint_copy_borrows_the_run_config"),
    ("S4 any grandparent config is borrowed", "dna_utils/args_txt_sign.py",
     '            if cand != d and os.path.basename(os.path.dirname(d)) != "epoch_ckpt":',
     "            if False:",
     "test_an_unrelated_grandparent_config_is_not_used"),
    ("S5 sign-only condition removed", "dna_utils/args_txt_sign.py",
     "        if x is None or x != -float(t):",
     "        if x is None:",
     "test_a_mismatched_value_is_not_overwritten"),
    ("S6 int repair returns a float", "dna_utils/args_txt_sign.py",
     "        elif isinstance(v, int):\n            out[k] = int(t)",
     "        elif False:\n            out[k] = int(t)",
     "test_parser_restores_negatives_from_config_pt"),
    ("S7 unreadable config.pt not caught", "dna_utils/args_txt_sign.py",
     "    except Exception:\n        return None",
     "    except ZeroDivisionError:\n        return None",
     "test_an_unreadable_config_repairs_nothing"),
    ("S8 scoring parser (slot_role_probe): repair never applied", "scripts/slot_role_probe.py",
     "    for _k, _v in _mod.repair(vars(ns), path).items():",
     "    for _k, _v in {}.items():",
     "test_scoring_parser_restores_the_sign_even_through_the_main_tree_regen"),
]


def digests():
    return {f: hashlib.sha256(open(os.path.join(WT, f), "rb").read()).hexdigest() for f in FILES}


def run_tests():
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", *TEST], cwd=SB, capture_output=True, text=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "GDNA_NUM_SEMANTIC_PARTS": "5", "PYTHONPATH": ""})
    return r.returncode, r.stdout + r.stderr


def main():
    before = digests(); os.makedirs(SB, exist_ok=True)
    subprocess.run(["rsync", "-a", "--delete", "--include=*/", "--include=*.py", "--include=pytest.ini", "--exclude=result/", "--exclude=*", WT + "/", SB + "/"], check=True)
    os.makedirs(os.path.join(SB, os.path.dirname(BC)), exist_ok=True); shutil.copy(os.path.join(WT, BC), os.path.join(SB, BC))
    rc, out = run_tests(); assert rc == 0, "unmutated copy must pass:\n" + out[-2000:]
    rep = {"sandbox": SB, "unmutated_pass": True, "mutants": []}
    for name, fn, old, new, marker in MUTANTS:
        p = os.path.join(SB, fn); src = open(p).read(); assert src.count(old) == 1, (name, src.count(old))
        open(p, "w").write(src.replace(old, new)); rc, out = run_tests(); open(p, "w").write(src)
        killed = rc != 0 and marker in out
        rep["mutants"].append({"name": name, "file": fn, "rc": rc, "marker": marker, "killed": killed,
                               "summary": [l for l in out.splitlines() if l.startswith("FAILED") or "passed" in l or "failed" in l][-4:]})
        print(("KILLED " if killed else "SURVIVED ") + name, flush=True)
    rc, out = run_tests(); rep["restored_copy_passes"] = rc == 0; rep["worktree_untouched"] = before == digests()
    rep["n_killed"] = sum(m["killed"] for m in rep["mutants"]); rep["n"] = len(rep["mutants"])
    json.dump(rep, open(OUT, "w"), indent=1)
    print(f"{rep['n_killed']}/{rep['n']} killed; restored copy passes: {rep['restored_copy_passes']}; worktree untouched: {rep['worktree_untouched']}")
    sys.exit(0 if (rep["n_killed"] == rep["n"] and rep["restored_copy_passes"] and rep["worktree_untouched"]) else 1)


if __name__ == "__main__":
    main()
