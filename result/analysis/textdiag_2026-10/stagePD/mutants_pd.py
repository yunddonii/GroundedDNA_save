"""Sandboxed mutant battery for the Stage PD code (never touches the worktree): same harness as stageK1/mutants_k1.py; each mutant
disables one whole condition or one predicate and must make tests/test_free_router.py fail with the declared test name."""
import hashlib, json, os, subprocess, sys

WT = "/home/yschoi/gdna_textdiag"
SB = "/tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/pd_mutants/tree"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mutants_pd.json")
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"; TEST = ["tests/test_free_router.py", "tests/test_epoch_checkpoint.py", "tests/test_codeword_codon_bijection_k64.py", "tests/test_codon_head_structure.py", "tests/test_text_slot_permutation.py"]
FILES = ("config.py", "loss_siglip2.py", "model_siglip2.py", "train_siglip2.py", "extraction_siglip2.py")
MUTANTS = [
    ("M1 model: student reads keys WITH grad", "model_siglip2.py",
     "_fa = self.free_router(visual_tokens_for_routing.detach(), visual_attention_mask)",
     "_fa = self.free_router(visual_tokens_for_routing, visual_attention_mask)", "test_plan_distillation_reaches_only_the_student"),
    ("M2 model: distillation router call keeps key grad", "model_siglip2.py",
     '_kw["visual_tokens"] = visual_tokens_for_routing.detach()', '_kw["visual_tokens"] = visual_tokens_for_routing',
     "test_stage1_training_makes_a_second_router_call_with_detached_keys"),
    ("M3 model: deployment keeps codebook-mean anchors", "model_siglip2.py",
     "                free_teacher_anchors = route_centroids.detach()\n            if not route_with_text:",
     "                free_teacher_anchors = route_centroids.detach()\n            if False:", "test_deployment_routes_with_the_student_anchors"),
    ("M4 model: deployment anchors not detached", "model_siglip2.py",
     "(_fa if self._free_router_grad else _fa.detach())", "(_fa if True else _fa.detach())",
     "test_no_other_loss_reaches_the_student_in_stage1_or_on_caption_free_forwards"),
    ("M5 model: stage-2 flag never set", "model_siglip2.py",
     "self._free_router_stage2 = bool(on)", "self._free_router_stage2 = False",
     "test_stage2_routes_training_with_the_frozen_student_and_adam_leaves_it_unchanged"),
    ("M6 model: stage 2 does not freeze the student", "model_siglip2.py",
     "        if on:\n            for p in self.free_router.parameters():", "        if False:\n            for p in self.free_router.parameters():",
     "test_stage2_routes_training_with_the_frozen_student_and_adam_leaves_it_unchanged"),
    ("M7 model: student init draws the global RNG", "model_siglip2.py",
     "torch.randn(num_local, dim, generator=g) * dim ** -0.5", "torch.randn(num_local, dim) * dim ** -0.5",
     "test_student_consumes_no_global_rng_and_shared_parameters_are_identical"),
    ("M8 loss: caption mask ignored", "loss_siglip2.py",
     '_ht = outputs.get("has_text_mask")\n                if _ht is not None:\n                    _valid = _valid &',
     '_ht = None\n                if _ht is not None:\n                    _valid = _valid &', "test_loss_matches_a_hand_computation_with_masks"),
    ("M9 loss: term not added to the total", "loss_siglip2.py",
     "total = total + self.lambda_plan_distill * loss_plan_distill", "total = total",
     "test_loss_matches_a_hand_computation_with_masks"),
    ("M10 loss: teacher not detached", "loss_siglip2.py",
     "_t = _pt.detach().float(); _s = _ps.float()", "_t = _pt.float(); _s = _ps.float()",
     "test_plan_distillation_reaches_only_the_student"),
    ("M11 trainer: validator not called in main", "train_siglip2.py", "    _validate_free_router_args(args)\n", "",
     "test_main_calls_the_validator_after_the_cibhash_validator_and_before_the_model"),
    ("M12 trainer: switch ignores the freeze epoch", "train_siglip2.py",
     "if (fe > 0 and e >= fe and getattr(model", "if (fe > 0 and getattr(model", "test_switch_helper_enters_stage2_once_at_the_freeze_epoch"),
    ("M13 trainer: untrained-student refusal disabled", "train_siglip2.py",
     "        if lam <= 0.0:\n            problems.append(\"--free_router anchors requires", "        if False:\n            problems.append(\"--free_router anchors requires",
     "test_validator_refuses"),
    ("M14 trainer: no-stage-2 refusal disabled", "train_siglip2.py",
     "        elif fe > 0 and fe >= last:", "        elif False:", "test_validator_refuses"),
    ("M15 extraction: student routing refused", "extraction_siglip2.py",
     'in ("codebook_mean", "memory", "predictor", "free_router")', 'in ("codebook_mean", "memory", "predictor")',
     "test_extraction_encodes_with_the_student_routing_and_matches_the_deployment_forward"),
    ("M16 trainer: deployment-mode constant lacks the student", "train_siglip2.py",
     '_DEPLOYMENT_ROUTING_MODES = ("codebook_mean", "memory", "predictor", "free_router")',
     '_DEPLOYMENT_ROUTING_MODES = ("codebook_mean", "memory", "predictor")',
     "test_trainer_no_text_check_accepts_the_student_routing_mode"),
    ("M17 trainer: no-text check back to the literal list", "train_siglip2.py",
     'if out_notext.get("routing_mode") not in _DEPLOYMENT_ROUTING_MODES:',
     'if out_notext.get("routing_mode") not in ("codebook_mean", "memory", "predictor"):',
     "test_trainer_no_text_check_accepts_the_student_routing_mode"),
    ("M18 loss: postmask target reads the pre-mask plan", "loss_siglip2.py",
     'else outputs.get("local_routing_matrix")', 'else outputs.get("routing_matrix_premask")',
     "test_postmask_target_is_the_pooled_plan_and_premask_is_unchanged"),
    ("M19 trainer: postmask-without-mask refusal disabled", "train_siglip2.py",
     "        if not (bool(getattr(args, \"routing_adaptive_topp\", False)) or", "        if False and not (bool(getattr(args, \"routing_adaptive_topp\", False)) or",
     "test_validator_refuses_an_inert_postmask_target"),
    ("M20 trainer: postmask-without-student refusal disabled", "train_siglip2.py",
     '        if mode != "anchors" or lam <= 0.0:\n            problems.append("--plan_distill_target postmask requires',
     '        if False:\n            problems.append("--plan_distill_target postmask requires',
     "test_validator_refuses_an_inert_postmask_target"),
    ("M21 trainer: slim keeps the backbone storage", "train_siglip2.py",
     "            if not (torch.is_tensor(v) and v.untyped_storage().data_ptr() in bb)}",
     "            if not (False and torch.is_tensor(v) and v.untyped_storage().data_ptr() in bb)}",
     "test_slim_drops_exactly_the_backbone_storage"),
    ("M22 trainer: epoch sidecar records the wrong epoch", "train_siglip2.py",
     "    _wcm(p,\n         checkpoint_epoch_zero_based=int(e),", "    _wcm(p,\n         checkpoint_epoch_zero_based=int(e) + 1,",
     "test_save_epoch_checkpoint_writes_a_scorable_directory"),
    ("M23 trainer: freeze-backbone refusal disabled", "train_siglip2.py",
     '    if k > 0 and not bool(getattr(args, "freeze_backbone", False)):', '    if False:',
     "test_validator"),
    ("M24 trainer: epoch checkpoints off the mid-eval epochs", "train_siglip2.py",
     "if _eck > 0 and (e + 1) % _eck == 0:", "if _eck > 0 and e % _eck == 0:",
     "test_main_calls_the_validator_and_the_loop_saves_on_the_mid_eval_epochs"),
    ("M25 model: student gradient switch ignored", "model_siglip2.py",
     "(_fa if self._free_router_grad else _fa.detach())", "(_fa.detach())",
     "test_free_router_grad_switch"),
    # (2026-10-15, addendum I) anchor distillation
    ("M26 model: teacher anchors never exposed", "model_siglip2.py",
     "free_teacher_anchors = route_centroids.detach()", "free_teacher_anchors = None",
     "test_teacher_anchors_are_the_caption_anchors_the_router_used_detached"),
    ("M27 model: teacher anchors not detached", "model_siglip2.py",
     "free_teacher_anchors = route_centroids.detach()", "free_teacher_anchors = route_centroids",
     "test_teacher_anchors_are_the_caption_anchors_the_router_used_detached"),
    ("M28 loss: anchor term ignores the caption mask", "loss_siglip2.py",
     '_ht = outputs.get("has_text_mask")\n                if _ht is not None:\n                    _rows = _ht',
     '_ht = None\n                if _ht is not None:\n                    _rows = _ht',
     "test_anchor_distillation_matches_a_hand_computation_with_masks"),
    ("M29 loss: anchor term not added to the total", "loss_siglip2.py",
     "total = total + self.lambda_anchor_distill * loss_anchor_distill", "total = total",
     "test_anchor_distillation_matches_a_hand_computation_with_masks"),
    ("M30 loss: student anchors detached (no gradient)", "loss_siglip2.py",
     "_cos = F.cosine_similarity(_sa.float(), _ta.detach().float(), dim=-1)",
     "_cos = F.cosine_similarity(_sa.detach().float(), _ta.detach().float(), dim=-1)",
     "test_anchor_distillation_reaches_only_the_student"),
    ("M31 trainer: inert anchor-distill refusal disabled", "train_siglip2.py",
     '    elif lad > 0.0 and (mode != "anchors" or lam <= 0.0):', "    elif False:",
     "test_validator_refuses_an_inert_or_negative_anchor_distill"),
    ("M32 trainer: anchor-distill log columns missing", "train_siglip2.py",
     "if _on('lambda_anchor_distill'):    keys.extend", "if False:    keys.extend",
     "test_anchor_distillation_columns_only_when_on"),
    # (2026-10-15, addendum J) the re-enabled codeword -> codon bijection (existing code)
    ("M33 loss: bijection not added to the total", "loss_siglip2.py",
     "total = total + eff_lambda_codeword_codon_sinkhorn * loss_codeword_codon_sinkhorn", "total = total",
     "test_total_adds_lambda_times_the_bijection_loss"),
    ("M34 model: codeword logits ignore the bijection lambda", "model_siglip2.py",
     "(_lam_sinkhorn + _lam_agg_ent", "(0.0 + _lam_agg_ent",
     "test_lambda_on_emits_logits_over_all_64_codewords_in_training_only"),
    # (2026-10-15, addendum K) codon-head structure
    ("M35 head: tree position 1 ignores the prefix", "model_siglip2.py",
     "        l1 = a1[rows, i0]                                                               # [B, 4]",
     "        l1 = a1[rows, 0 * i0]                                                           # [B, 4]",
     "test_tree_selects_the_prefix_classifiers"),
    ("M36 head: tree position 2 prefix index swapped", "model_siglip2.py",
     "        l2 = a2[rows, i0 * 4 + i1]", "        l2 = a2[rows, i1 * 4 + i0]",
     "test_tree_selects_the_prefix_classifiers"),
    ("M37 head: no straight-through into position 0", "model_siglip2.py",
     "            l1 = l1 + ((s0 - s0.detach()).unsqueeze(-1) * a1).sum(dim=1)",
     "            l1 = l1 + ((s0 - s0).detach().unsqueeze(-1) * a1).sum(dim=1)",
     "test_tree_gradient_reaches_the_selected_classifiers_and_the_earlier_position"),
    ("M38 head: exact joint in the wrong order", "model_siglip2.py",
     "        joint = ((p0.unsqueeze(-1) * p1).reshape(B, 16).unsqueeze(-1) * p2).reshape(B, 64)",
     "        joint = ((p0.unsqueeze(-1) * p1).transpose(1, 2).reshape(B, 16).unsqueeze(-1) * p2).reshape(B, 64)",
     "test_tree_exact_joint_is_the_chain_rule_product_in_outer_product_order"),
    ("M39 head: new classifiers drawn at random", "model_siglip2.py",
     "            self.pos1_w = nn.Parameter(w0.unsqueeze(0).repeat(n1, 1, 1))",
     "            self.pos1_w = nn.Parameter(torch.randn_like(w0).unsqueeze(0).repeat(n1, 1, 1))",
     "test_structure_consumes_no_global_rng_and_shared_parameters_are_identical"),
    ("M40 head: incompatible-option refusal disabled", "model_siglip2.py",
     "            if bad:\n                raise ValueError(f\"[CodonHead] structure=", "            if False:\n                raise ValueError(f\"[CodonHead] structure=",
     "test_codon_head_refuses_incompatible_options"),
    ("M41 head: decode_codeword ignores the structure", "model_siglip2.py",
     "        if self.structure != \"shared\":\n            return self._structured_logits(h, train=False)[0]",
     "        if False:\n            return self._structured_logits(h, train=False)[0]",
     "test_decode_codeword_is_the_greedy_eval_forward"),
    ("M42 model: structure not passed to the heads", "model_siglip2.py",
     "                    structure=self.codon_head_structure,\n", "",
     "test_structure_consumes_no_global_rng_and_shared_parameters_are_identical"),
    ("M43 model: codeword-level-loss refusal disabled", "model_siglip2.py",
     "            if self._compute_codeword_codon_logits:\n                raise ValueError(\"--codon_head_structure",
     "            if False:\n                raise ValueError(\"--codon_head_structure",
     "test_model_refuses_codeword_level_codon_losses_with_a_structured_head"),
    ("M44 model: exact joint not exposed", "model_siglip2.py",
     "                             if joint_list and all(j is not None for j in joint_list) else None)",
     "                             if False else None)",
     "test_step0_equals_the_legacy_head_in_the_full_forward"),
    ("M45 loss: codon_joint ignores the exact joint", "loss_siglip2.py",
     "            if _jp is not None:\n                # (2026-10-15, addendum K)", "            if False:\n                # (2026-10-15, addendum K)",
     "test_codon_joint_uses_the_exact_joint_when_provided"),
    # (2026-10-16, addendum N) axis-permutation control
    ("M46 model: permutation never applied", "model_siglip2.py",
     "        if self.text_slot_perm is not None:\n            if part_input_ids is not None:",
     "        if False:\n            if part_input_ids is not None:", "test_permutation_equals_reordered_captions"),
    ("M47 model: permutation also moves the global slot", "model_siglip2.py",
     "            _idx = [0] + [1 + p for p in self.text_slot_perm]", "            _idx = [1 + p for p in self.text_slot_perm] + [0]",
     "test_permutation_equals_reordered_captions"),
    ("M48 model: inverse permutation applied", "model_siglip2.py",
     "            _idx = [0] + [1 + p for p in self.text_slot_perm]",
     "            _idx = [0] + [1 + self.text_slot_perm.index(k) for k in range(len(self.text_slot_perm))]",
     "test_permutation_equals_reordered_captions"),
    ("M49 model: incompatible-option refusal disabled", "model_siglip2.py",
     "            if bad:\n                raise ValueError(f\"--text_slot_permutation is incompatible",
     "            if False:\n                raise ValueError(f\"--text_slot_permutation is incompatible",
     "test_incompatible_options_are_refused"),
    ("M50 model: non-permutation check disabled", "model_siglip2.py",
     "            if sorted(_perm) != list(range(NUM_LOCAL_PARTS)):", "            if False:",
     "test_malformed_permutations_are_refused"),
    ("M51 model: live tokenizer path not refused", "model_siglip2.py",
     "            if part_input_ids is not None:\n                raise ValueError(\"--text_slot_permutation supports only",
     "            if False:\n                raise ValueError(\"--text_slot_permutation supports only",
     "test_live_tokenizer_path_is_refused"),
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
