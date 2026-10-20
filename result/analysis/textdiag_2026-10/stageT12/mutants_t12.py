"""Sandboxed mutant battery for the T1/T2 code (never touches the worktree): same harness as stageK1/mutants_k1.py; each mutant
disables one whole condition or one predicate and must make tests/test_cibhash_path.py fail with the declared test name."""
import hashlib, json, os, subprocess, sys

WT = "/home/yschoi/gdna_textdiag"
SB = "/tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/t12_mutants/tree"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mutants_t12.json")
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"; TEST = "tests/test_cibhash_path.py"
FILES = ("config.py", "loss_siglip2.py", "model_siglip2.py", "train_siglip2.py")
MUTANTS = [
    ("M1 loss: transformed space ignored", "loss_siglip2.py",
     '(outputs.get("text_part_transformed") if getattr(self, "cibhash_dynamic_tau_space", "raw") == "transformed"\n                 else outputs.get("text_global_feat"))',
     'outputs.get("text_global_feat")', "test_transformed_space_hands_the_dynamic_tau_the_transformed_caption_features"),
    ("M2 loss: notext path reads the caption forwards", "loss_siglip2.py",
     "_nt_n, _nt_k = _cibhash_pair(outputs_notext, outputs_notext_view2)", "_nt_n, _nt_k = _cibhash_pair(outputs, outputs_view2)",
     "test_notext_path_uses_the_caption_free_forwards_and_refuses_a_missing_pair"),
    ("M3 loss: missing-pair refusal disabled", "loss_siglip2.py",
     "if outputs_notext is None or outputs_notext_view2 is None:\n                    raise ValueError(\"[cibhash_path %s]",
     "if False:\n                    raise ValueError(\"[cibhash_path %s]", "test_notext_path_uses_the_caption_free_forwards_and_refuses_a_missing_pair"),
    ("M4 loss: 'both' weight dropped", "loss_siglip2.py",
     "loss_cibhash_ntxent_v = (1.0 - _w) * _tx_n + _w * _nt_n", "loss_cibhash_ntxent_v = _tx_n",
     "test_both_is_the_weighted_sum_of_the_two_single_paths_and_leaves_other_terms_unchanged"),
    ("M5 trainer: notext/both refusals disabled", "train_siglip2.py",
     '    if path in ("notext", "both"):\n        if float(getattr(args, "lambda_cibhash_ntxent", 0.0)) <= 0.0:',
     '    if False:\n        if float(getattr(args, "lambda_cibhash_ntxent", 0.0)) <= 0.0:', "test_validator_refuses"),
    ("M6 trainer: validator not called in main", "train_siglip2.py", "    _validate_cibhash_path_args(args)\n", "",
     "test_main_calls_the_validator_after_the_text_code_kl_validator_and_before_the_model"),
    ("M7 trainer: transformed-without-dynamic-tau refusal disabled", "train_siglip2.py",
     '    if space == "transformed" and not bool(getattr(args, "cibhash_dynamic_tau", False)):', '    if False:', "test_validator_refuses"),
]


def digests():
    return {f: hashlib.sha256(open(os.path.join(WT, f), "rb").read()).hexdigest() for f in FILES}


def run_tests():
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", TEST], cwd=SB, capture_output=True, text=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "GDNA_NUM_SEMANTIC_PARTS": "5", "PYTHONPATH": ""})
    return r.returncode, r.stdout + r.stderr


def main():
    before = digests(); os.makedirs(SB, exist_ok=True)
    subprocess.run(["rsync", "-a", "--delete", "--include=*/", "--include=*.py", "--exclude=result/", "--exclude=*", WT + "/", SB + "/"], check=True)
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
