"""Sandboxed mutant battery for --text_whiten_per_slot (2026-10-22, stage V6 centering arm; never touches the worktree): harness of
stagePD/mutants_r.py; each mutant disables one whole condition or one predicate and must make tests/test_text_whiten_per_slot.py fail with
the declared test name. W8 and W9 are caught by a crash (the shared code path cannot run on per-slot buffers; W8 by the designed _whiten guard)."""
import hashlib, json, os, subprocess, sys

WT = "/home/yschoi/gdna_textdiag"
SB = "/tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/w_mutants/tree"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mutants_w.json")
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"; TEST = ["tests/test_text_whiten_per_slot.py"]
FILES = ("config.py", "loss_siglip2.py", "model_siglip2.py", "train_siglip2.py", "extraction_siglip2.py", "models/adapters.py", "tests/test_text_whiten_per_slot.py")
MUTANTS = [
    ("W1 _whiten_slots ignores the slot (slot-offset stats for every column)", "model_siglip2.py",
     "        mu = self.text_whiten_mu[slot_offset:slot_offset + M_]                     # [M', D]\n        W = self.text_whiten_W[slot_offset:slot_offset + M_]                       # [M', D, D]",
     "        mu = self.text_whiten_mu[slot_offset:slot_offset + 1].expand(M_, -1)\n        W = self.text_whiten_W[slot_offset:slot_offset + 1].expand(M_, -1, -1)",
     "test_text_tokens_match_hand_computation"),
    ("W2 loader builds every W_m from slot 0's spectrum", "model_siglip2.py",
     "(_S_np[m] + _eps) ** (-_gamma)", "(_S_np[0] + _eps) ** (-_gamma)", "test_text_tokens_match_hand_computation"),
    ("W3 per-image mean subtracted inside the per-slot transform", "model_siglip2.py",
     'return torch.einsum("bmd,mde->bme", x.to(mu.dtype) - mu.unsqueeze(0), W)',
     'return torch.einsum("bmd,mde->bme", x.to(mu.dtype) - x.to(mu.dtype).mean(1, keepdim=True) - mu.unsqueeze(0), W)',
     "test_other_slots_anchors_do_not_move_without_axis_centering"),
    ("W4 npz / flag mismatch check disabled", "model_siglip2.py",
     "            if (_mu_np.ndim == 2) != self._text_whiten_per_slot:", "            if False:", "test_refusals"),
    ("W5 per-slot without partial_whiten accepted", "model_siglip2.py",
     '        if self._text_whiten_per_slot and self.text_embed_transform != "partial_whiten":', "        if False:", "test_refusals"),
    ("W6 shared _whiten(flat) allowed under per-slot", "model_siglip2.py",
     "        if self._text_whiten_per_slot:\n            raise RuntimeError(\"[model_siglip2] _whiten(flat) is the shared transform",
     "        if False:\n            raise RuntimeError(\"[model_siglip2] _whiten(flat) is the shared transform", "test_refusals"),
    ("W7 parser default flipped to per-slot", "config.py",
     "            dest='text_whiten_per_slot', action='store_true', default=False,",
     "            dest='text_whiten_per_slot', action='store_true', default=True,", "test_parser_default_is_shared"),
    ("W8 main forward per-slot branch disabled (falls to the shared code; the _whiten guard fires)", "model_siglip2.py",
     '            elif _tx_mode == "partial_whiten" and self._text_whiten_per_slot:\n                raw = self._whiten_slots(raw, 0)',
     '            elif False:\n                raw = self._whiten_slots(raw, 0)', "test_text_tokens_match_hand_computation"),
    ("W9 foil / counterfactual pooled path per-slot branch disabled", "model_siglip2.py",
     "            if self._text_whiten_per_slot:                                        # (2026-10-22) slot m uses (mu_m, W_m)\n                raw = self._whiten_slots(raw, 0).to(original_dtype)",
     "            if False:\n                raw = self._whiten_slots(raw, 0).to(original_dtype)", "test_pooled_loss_path_matches_the_forward"),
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
