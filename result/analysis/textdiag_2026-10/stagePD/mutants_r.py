"""Sandboxed mutant battery for addendum R (--text_adapter_form clip_adapter) (never touches the worktree): same harness as stageK1/mutants_k1.py; each mutant
disables one whole condition or one predicate and must make tests/test_free_router.py fail with the declared test name."""
import hashlib, json, os, subprocess, sys

WT = "/home/yschoi/gdna_textdiag"
SB = "/tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/r_mutants/tree"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mutants_r.json")
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"; TEST = ["tests/test_text_adapter_form.py"]
FILES = ("config.py", "loss_siglip2.py", "model_siglip2.py", "train_siglip2.py", "extraction_siglip2.py", "models/adapters.py")
MUTANTS = [
    ("R1 adapters: alpha mixing dropped", "models/adapters.py",
     "h = (1.0 - self.alpha) * x + self.alpha * self.up(self.act(self.down(x)))", "h = x + self.up(self.act(self.down(x)))",
     "test_output_matches_hand_computation_and_starts_linear"),
    ("R2 adapters: projection not shared", "models/adapters.py",
     "    return nn.ModuleList([ClipStyleTextAdapter(in_dim, out_dim, bottleneck, alpha, proj) for _ in range(int(n_slots))])",
     "    return nn.ModuleList([ClipStyleTextAdapter(in_dim, out_dim, bottleneck, alpha, nn.Linear(in_dim, out_dim)) for _ in range(int(n_slots))])",
     "test_projection_is_shared_and_gradients_reach_the_right_modules"),
    ("R3 adapters: up layer not zero-initialised", "models/adapters.py",
     "        nn.init.zeros_(self.up.weight)\n        nn.init.zeros_(self.up.bias)\n", "",
     "test_output_matches_hand_computation_and_starts_linear"),
    ("R4 model: new adapters draw the global RNG", "model_siglip2.py",
     "            with torch.random.fork_rng(devices=[]):\n                torch.manual_seed(20261021)\n                self.text_adapter = build_clip_style_text_adapters(",
     "            if True:\n                self.text_adapter = build_clip_style_text_adapters(",
     "test_arm_consumes_the_global_rng_like_the_default"),
    ("R5 model: flag ignored", "model_siglip2.py",
     '        if self.text_adapter_form == "clip_adapter":\n            if not self.per_slot_text_adapter',
     '        if False:\n            if not self.per_slot_text_adapter',
     "test_projection_is_shared_and_gradients_reach_the_right_modules"),
    ("R6 model: incompatible-option refusal disabled", "model_siglip2.py",
     "            if not self.per_slot_text_adapter or self.adapter_type != \"mlp\" or _text_hidden_override is not None:",
     "            if False:", "test_incompatible_options_are_refused"),
    ("R7 adapters: alpha range check disabled", "models/adapters.py",
     "        if not (0.0 < float(alpha) <= 1.0):", "        if False:", "test_bad_alpha_or_bottleneck_is_refused"),
    ("R8 model: unknown form accepted", "model_siglip2.py",
     '        if self.text_adapter_form not in ("mlp", "clip_adapter"):', "        if False:", "test_unknown_form_is_refused"),
    # (2026-10-21, addendum R2) per-slot projections
    ("R9 adapters: per-slot request still shares one projection", "models/adapters.py",
     "    if shared:\n        proj = nn.Linear(in_dim, out_dim)", "    if True:\n        proj = nn.Linear(in_dim, out_dim)",
     "test_per_slot_projections_are_separate_and_paired_by_seed"),
    ("R10 model: per_slot without clip_adapter accepted", "model_siglip2.py",
     '        if self.text_adapter_proj != "shared" and self.text_adapter_form != "clip_adapter":', "        if False:",
     "test_per_slot_projection_needs_the_clip_adapter_form"),
    ("R11 model: unknown projection mode accepted", "model_siglip2.py",
     '        if self.text_adapter_proj not in ("shared", "per_slot"):', "        if False:",
     "test_per_slot_projection_needs_the_clip_adapter_form"),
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
