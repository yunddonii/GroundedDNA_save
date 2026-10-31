"""Sandboxed mutant battery for --plan_distill_select kl_lowest (2026-10-22, stage V6 addendum Z: D3; never touches the worktree): harness of
mutants_d.py; each mutant disables one whole condition or one predicate and must make tests/test_plan_distill_select.py fail with the declared
test name. Not mutated (equivalent by construction): detaching the KL before the sort (sort indices carry no gradient either way) and the
stable flag (float KL ties do not occur in the fixtures)."""
import hashlib, json, os, subprocess, sys

WT = "/home/yschoi/gdna_textdiag"
SB = "/tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/z_mutants/tree"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mutants_z.json")
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"; TEST = ["tests/test_plan_distill_select.py"]
FILES = ("config.py", "loss_siglip2.py", "model_siglip2.py", "train_siglip2.py", "tests/test_plan_distill_select.py", "tests/test_student_ss.py")
MUTANTS = [
    ("Z1 selection disabled", "loss_siglip2.py", 'if self.plan_distill_select == "kl_lowest":\n                    # (2026-10-22, addendum Z: D3)',
     'if False:\n                    # (2026-10-22, addendum Z: D3)', "test_kl_lowest_matches_the_hand_computation"),
    ("Z2 highest KL kept instead of lowest", "loss_siglip2.py", '_score = _kl.detach().masked_fill(~_valid, float("inf"))',
     '_score = (-_kl.detach()).masked_fill(~_valid, float("inf"))', "test_kl_lowest_matches_the_hand_computation"),
    ("Z3 invalid patches ranked with the valid ones", "loss_siglip2.py", '_score = _kl.detach().masked_fill(~_valid, float("inf"))',
     "_score = _kl.detach()", "test_a_row_with_one_valid_patch_keeps_it"),
    ("Z4 floor instead of ceil", "loss_siglip2.py", "_k = torch.ceil(_n.to(torch.float64)", "_k = torch.floor(_n.to(torch.float64)",
     "test_a_row_with_one_valid_patch_keeps_it"),
    ("Z5 selection not applied to the mean", "loss_siglip2.py", "                    _valid = _sel\n", "                    pass\n",
     "test_only_selected_patches_send_gradient_to_the_student_plan"),
    ("Z6 kept fraction over all entries", "loss_siglip2.py", "(_sel.sum().float() / _valid.sum().float())", "(_sel.sum().float() / _valid.numel())",
     "test_caption_and_student_rows_stay_excluded_before_selection"),
    ("Z7 loss accepts keep outside (0, 1]", "loss_siglip2.py", "        if not (0.0 < self.plan_distill_keep <= 1.0):\n            raise ValueError(f\"plan_distill_keep",
     "        if False:\n            raise ValueError(f\"plan_distill_keep", "test_loss_refuses_bad_values"),
    ("Z8 validator: student requirement removed", "train_siglip2.py",
     '        if mode != "anchors" or lam <= 0.0:\n            problems.append("--plan_distill_select kl_lowest requires',
     '        if False:\n            problems.append("--plan_distill_select kl_lowest requires', "test_validator_refuses"),
    ("Z9 validator: keep 1.0 with kl_lowest accepted", "train_siglip2.py", "        if keep == 1.0:\n            problems.append(\"--plan_distill_select kl_lowest with",
     "        if False:\n            problems.append(\"--plan_distill_select kl_lowest with", "test_validator_refuses"),
    ("Z10 validator: keep < 1 with select all accepted", "train_siglip2.py", "    elif sel == \"all\" and keep != 1.0:", "    elif False:",
     "test_validator_refuses"),
    ("Z11 log column never added", "train_siglip2.py", "    if str(getattr(args, 'plan_distill_select', 'all') or 'all') == 'kl_lowest':", "    if False:",
     "test_log_column_only_with_kl_lowest"),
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
