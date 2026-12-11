"""Sandboxed mutant battery for the K1' code (never touches the worktree). Copies every *.py of the worktree (plus tests/)
into a scratch tree, proves the unmutated copy passes tests/test_text_code_kl_share.py, then applies one mutant at a time
(each disables one whole condition or one predicate), runs the test file in the copy, and requires rc != 0 with the declared
marker (a failing test's name) in the output. Restores the file after each mutant; verifies the worktree digests before and
after. Writes stageK1/mutants_k1.json. Usage: mutants_k1.py"""
import hashlib, json, os, subprocess, sys

WT = "/home/yschoi/gdna_textdiag"
SB = "/tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/k1_mutants/tree"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mutants_k1.json")
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
FILES = ("config.py", "loss_siglip2.py", "model_siglip2.py", "train_siglip2.py")
MUTANTS = [
    ("M1 loss: sharing branch never entered", "loss_siglip2.py",
     "            if self.text_code_kl_share > 0.0:\n                # (2026-10-12, K1') replace",
     "            if False:\n                # (2026-10-12, K1') replace", "test_share_positive_enters_the_sharing_branch"),
    ("M2 loss: self row not excluded from the mates", "loss_siglip2.py",
     "col_ok = valid.unsqueeze(0) & ~eye", "col_ok = valid.unsqueeze(0) & torch.ones_like(eye)", "test_soft_targets_match_the_hand_computation"),
    ("M3 loss: caption-less rows allowed as mates", "loss_siglip2.py",
     "            valid = (torch.ones(B, dtype=torch.bool, device=sim.device) if has_text is None\n                     else has_text.to(device=sim.device, dtype=torch.bool))",
     "            valid = torch.ones(B, dtype=torch.bool, device=sim.device)", "test_soft_targets_match_the_hand_computation"),
    ("M4 loss: shared part dropped from the target", "loss_siglip2.py",
     "return (1.0 - s_row) * p_t.detach() + s_row * shared", "return p_t.detach()", "test_soft_targets_match_the_hand_computation"),
    ("M5 loss: notext path reads the caption forward", "loss_siglip2.py",
     "                _src = outputs_notext\n", "                _src = outputs\n", "test_criterion_path_text_uses_the_caption_forward_and_notext_uses_the_extra_forward"),
    ("M6 model: transformed caption features not exposed", "model_siglip2.py",
     "            text_part_transformed = raw.detach()                                # (2026-10-12, K1')\n", "",
     "test_model_exposes_transformed_caption_features_and_the_has_text_mask"),
    ("M7 quantizer: one-shot skip ignored", "model_siglip2.py",
     "and not self.bypass and not _skip_once:", "and not self.bypass:", "test_ema_skip_once_leaves_the_codebook_unchanged_and_is_consumed"),
    ("M8 trainer: notext refusals disabled", "train_siglip2.py",
     '    if path == "notext":\n        if lam <= 0.0:', '    if False:\n        if lam <= 0.0:', "test_validator_refuses"),
    ("M9 trainer: gate ignores using_cache", "train_siglip2.py",
     "    return bool(using_cache) and bool(active)", "    return bool(active)", "test_k1d_gate"),
    ("M10 trainer: validator not called in main", "train_siglip2.py",
     "    _validate_text_code_kl_share_args(args)\n", "", "test_main_calls_the_validator_after_the_routing_key_validator_and_before_the_model"),
    ("M11 model: has_text_mask not exposed", "model_siglip2.py",
     '"has_text_mask":                cached_has_text,', '"has_text_mask":                None,',
     "test_model_exposes_transformed_caption_features_and_the_has_text_mask"),
]


def digests():
    return {f: hashlib.sha256(open(os.path.join(WT, f), "rb").read()).hexdigest() for f in FILES}


def run_tests():
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_text_code_kl_share.py"], cwd=SB, capture_output=True, text=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "GDNA_NUM_SEMANTIC_PARTS": "5", "PYTHONPATH": ""})
    return r.returncode, r.stdout + r.stderr


def main():
    before = digests()
    os.makedirs(SB, exist_ok=True)
    subprocess.run(["rsync", "-a", "--delete", "--include=*/", "--include=*.py", "--exclude=result/", "--exclude=*", WT + "/", SB + "/"], check=True)
    assert os.path.realpath(SB) != os.path.realpath(WT)
    rc, out = run_tests()
    assert rc == 0, "unmutated sandbox copy must pass:\n" + out[-2000:]
    rep = {"sandbox": SB, "unmutated_pass": True, "mutants": []}
    for name, fn, old, new, marker in MUTANTS:
        p = os.path.join(SB, fn); src = open(p).read()
        assert src.count(old) == 1, (name, src.count(old))
        open(p, "w").write(src.replace(old, new))
        rc, out = run_tests()
        open(p, "w").write(src)
        killed = rc != 0 and marker in out
        rep["mutants"].append({"name": name, "file": fn, "rc": rc, "marker": marker, "killed": killed,
                               "summary": [l for l in out.splitlines() if l.startswith("FAILED") or "passed" in l or "failed" in l][-4:]})
        print(("KILLED " if killed else "SURVIVED ") + name, flush=True)
    rc, out = run_tests(); rep["restored_copy_passes"] = rc == 0
    after = digests(); rep["worktree_untouched"] = before == after
    rep["n_killed"] = sum(m["killed"] for m in rep["mutants"]); rep["n"] = len(rep["mutants"])
    json.dump(rep, open(OUT, "w"), indent=1)
    print(f"{rep['n_killed']}/{rep['n']} killed; restored copy passes: {rep['restored_copy_passes']}; worktree untouched: {rep['worktree_untouched']}")
    sys.exit(0 if (rep["n_killed"] == rep["n"] and rep["restored_copy_passes"] and rep["worktree_untouched"]) else 1)


if __name__ == "__main__":
    main()
