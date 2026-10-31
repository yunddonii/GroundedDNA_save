"""Sandboxed mutant battery for --anchor_ss_source free_router (2026-10-22, stage V6 addendum Y: D1 + D2; never touches the worktree): harness of
mutants_w.py; each mutant disables one whole condition or one predicate and must make tests/test_student_ss.py fail with the declared test name."""
import hashlib, json, os, subprocess, sys

WT = "/home/yschoi/gdna_textdiag"
SB = "/tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/d_mutants/tree"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mutants_d.json")
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"; TEST = ["tests/test_student_ss.py"]
FILES = ("config.py", "loss_siglip2.py", "model_siglip2.py", "train_siglip2.py", "extraction_siglip2.py", "models/adapters.py", "tests/test_student_ss.py")
MUTANTS = [
    ("D1 student swap disabled", "model_siglip2.py",
     'if self.training and self.anchor_ss_source == "free_router" and self._anchor_ss_p > 0.0:', "if False:",
     "test_p_one_routes_every_row_with_the_student_and_keeps_the_caption_teacher"),
    ("D2 student anchors not detached in the swap", "model_siglip2.py",
     "_fa_d = _fa.detach().to(route_centroids.dtype)", "_fa_d = _fa.to(route_centroids.dtype)",
     "test_p_one_routes_every_row_with_the_student_and_keeps_the_caption_teacher"),
    ("D3 teacher anchors taken after the swap", "model_siglip2.py",
     "                    anchor_ss_mask = student_routed_mask\n            if not route_with_text:",
     "                    anchor_ss_mask = student_routed_mask\n                    free_teacher_anchors = route_centroids.detach()\n            if not route_with_text:",
     "test_p_one_routes_every_row_with_the_student_and_keeps_the_caption_teacher"),
    ("D4 swap also in eval", "model_siglip2.py",
     'if self.training and self.anchor_ss_source == "free_router"', 'if self.anchor_ss_source == "free_router"',
     "test_eval_never_swaps_and_a_model_without_a_student_ignores_the_source"),
    ("D5 mask drawn from the global RNG", "model_siglip2.py",
     "_u = torch.rand((B,), generator=_g) if _g is not None else torch.rand((B,))\n                        student_routed_mask",
     "_u = torch.rand((B,))\n                        student_routed_mask",
     "test_partial_p_swaps_exactly_the_drawn_rows_and_leaves_the_global_rng_alone"),
    ("D6 plan distillation keeps student-routed rows", "loss_siglip2.py",
     "                if _srm is not None:\n                    _valid = _valid & ~_srm", "                if False:\n                    _valid = _valid & ~_srm",
     "test_plan_distillation_is_computed_on_caption_routed_rows_only"),
    ("D7 plan agreement not masked on student rows", "model_siglip2.py",
     'free_plan_agree = free_plan_agree.masked_fill(student_routed_mask, float("nan"))', "pass",
     "test_partial_p_swaps_exactly_the_drawn_rows_and_leaves_the_global_rng_alone"),
    ("D8 validator: student requirement removed", "train_siglip2.py",
     '        if str(getattr(args, "free_router", "none") or "none") != "anchors":\n            raise ValueError("--anchor_ss_source free_router requires --free_router anchors',
     '        if False:\n            raise ValueError("--anchor_ss_source free_router requires --free_router anchors',
     "test_validator_refuses"),
    ("D9 log columns never added", "train_siglip2.py",
     "    if str(getattr(args, 'anchor_ss_source', 'image') or 'image') == 'free_router':", "    if False:",
     "test_log_columns_only_with_the_source_on"),
]


def digests():
    return {f: hashlib.sha256(open(os.path.join(WT, f), "rb").read()).hexdigest() for f in FILES}


def run_tests():
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", *TEST], cwd=SB, capture_output=True, text=True,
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
