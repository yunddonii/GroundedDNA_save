"""Sandboxed mutant battery for --routing_space clip_dense / --lambda_ground_distill (2026-10-25, stage V6 addenda AA / AB; never touches the
worktree): harness of mutants_z.py; each mutant disables one whole condition or one predicate (no shape-crash mutants) and must make
tests/test_routing_space.py fail with the declared test name. Not mutated (equivalent by construction): the no_grad around the frozen CLIP head
(the backbone parameters are frozen, so the keys carry no gradient either way) and the detach of the grounding target in the loss (it is
computed under no_grad)."""
import hashlib, json, os, subprocess, sys

WT = "/home/yschoi/gdna_textdiag"
SB = "/tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/ab_mutants/tree"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mutants_ab.json")
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"; TEST = ["tests/test_routing_space.py"]
FILES = ("config.py", "loss_siglip2.py", "model_siglip2.py", "train_siglip2.py", "tests/test_routing_space.py", "tests/test_train_routing_mode.py", "tests/test_routing_key_source.py")
MUTANTS = [
    ("AA1 clip_dense routing branch disabled", "model_siglip2.py",
     '        if self.routing_space == "clip_dense":\n            visual_tokens_for_routing = clip_dense_keys',
     '        if False:\n            visual_tokens_for_routing = clip_dense_keys',
     "test_clip_dense_training_routes_on_clip_keys_and_raw_captions"),
    ("AA2 caption anchors off by one slot", "model_siglip2.py",
     "route_centroids = cached_text_part_raw[:, 1:1 + NUM_LOCAL_PARTS].to(visual_tokens.dtype)",
     "route_centroids = cached_text_part_raw[:, 0:NUM_LOCAL_PARTS].to(visual_tokens.dtype)",
     "test_clip_dense_training_routes_on_clip_keys_and_raw_captions"),
    ("AA3 student kept at d_model", "model_siglip2.py",
     "FreeAnchorRouter(int(proj_dim) if self.routing_space == \"clip_dense\" else self.d_model, NUM_LOCAL_PARTS)",
     "FreeAnchorRouter(self.d_model, NUM_LOCAL_PARTS)",
     "test_clip_dense_training_routes_on_clip_keys_and_raw_captions"),
    ("AA4 model: axis_center refusal removed", "model_siglip2.py",
     '                if str(getattr(args, "axis_center", "none") or "none") != "none":\n                    raise ValueError("--routing_space clip_dense requires --axis_center none")',
     '                if False:\n                    raise ValueError("--routing_space clip_dense requires --axis_center none")',
     "test_model_refusals"),
    ("AA5 validator: student requirement removed", "train_siglip2.py",
     '        if str(getattr(args, "free_router", "none") or "none") != "anchors":\n            problems.append("--routing_space clip_dense requires --free_router anchors")',
     '        if False:\n            problems.append("--routing_space clip_dense requires --free_router anchors")',
     "test_validator_refuses"),
    ("AB1 grounding plan never computed", "model_siglip2.py",
     "        if self.ground_distill_on and route_with_text and self.training:",
     "        if False:",
     "test_ground_distill_adds_only_the_target_plan"),
    ("AB2 grounding plan also in eval / without captions", "model_siglip2.py",
     "        if self.ground_distill_on and route_with_text and self.training:",
     "        if self.ground_distill_on and clip_dense_keys is not None and cached_text_part_raw is not None:",
     "test_ground_distill_adds_only_the_target_plan"),
    ("AB3 grounding target = the caption-routed inputs", "model_siglip2.py",
     '                _gkw["visual_tokens"] = clip_dense_keys\n                _gkw["text_part_tokens"] = cached_text_part_raw[:, 1:1 + NUM_LOCAL_PARTS].to(clip_dense_keys.dtype)\n',
     "",
     "test_ground_distill_adds_only_the_target_plan"),
    ("AB4 loss not added to the total", "loss_siglip2.py",
     "            total = total + self.lambda_ground_distill * loss_ground_distill",
     "            total = total",
     "test_ground_distill_loss_matches_hand_and_reaches_the_adapter"),
    ("AB5 caption mask ignored", "loss_siglip2.py",
     "                    _gv = _gv & _ht.to(device=_gv.device, dtype=torch.bool).unsqueeze(-1)",
     "                    pass",
     "test_ground_distill_loss_matches_hand_and_reaches_the_adapter"),
    ("AB6 KL direction swapped", "loss_siglip2.py",
     "_gkl = (_gn * (_gn.clamp_min(1e-12).log() - _tn.clamp_min(1e-12).log())).sum(dim=-1)",
     "_gkl = (_tn * (_tn.clamp_min(1e-12).log() - _gn.clamp_min(1e-12).log())).sum(dim=-1)",
     "test_ground_distill_loss_matches_hand_and_reaches_the_adapter"),
    ("AB7 validator: clip_dense + grounding accepted", "train_siglip2.py",
     "    if space == \"clip_dense\" and lam > 0.0:\n        problems.append(",
     "    if False:\n        problems.append(",
     "test_validator_refuses"),
    ("AB8 log column never added", "train_siglip2.py",
     "    if _on('lambda_ground_distill'):    keys.append('loss_ground_distill')",
     "    if False:    keys.append('loss_ground_distill')",
     "test_log_column_only_with_ground_distill"),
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
