"""Apply the addendum-SOT source change to a tree (default /home/yschoi/gdna_textdiag). Exact-match replacements, each must occur once."""
import os, shutil, sys

T = sys.argv[1] if len(sys.argv) > 1 else "/home/yschoi/gdna_textdiag"
HERE = os.path.dirname(os.path.abspath(__file__))


def rep(path, old, new):
    p = os.path.join(T, path); s = open(p).read()
    assert s.count(old) == 1, (path, s.count(old), old[:80])
    open(p, "w").write(s.replace(old, new))


# 1) the solver module
dst = os.path.join(T, "models", "sparse_ot.py")
assert not os.path.exists(dst), dst
shutil.copyfile(os.path.join(HERE, "models", "sparse_ot.py"), dst)

# 2) config flag (after --routing_plan_detach_pool)
rep("config.py",
    "                 'pool / route_global_text) with --routing_space adapted.')\n",
    "                 'pool / route_global_text) with --routing_space adapted.')\n"
    "        siglip2_arg.add_argument('--routing_sparse_ot_gamma_per_eps', dest='routing_sparse_ot_gamma_per_eps',\n"
    "            type=float, default=None,\n"
    "            help='(2026-10-29, stage V6 addendum SOT) the plan used downstream (slot pooling, the Wasserstein term, the '\n"
    "                 'teacher side of plan distillation, deployment) becomes the quadratically regularised unbalanced OT plan '\n"
    "                 '(models/sparse_ot.py; Blondel et al. 2018 with the router\\'s KL-relaxed marginals; exact zeros, an adaptive '\n"
    "                 'number of slots per patch) with gamma = this value x the current Sinkhorn epsilon (400: gamma 400 -> 40 as '\n"
    "                 'epsilon anneals 1 -> .1). It replaces the routing mask: the entropic plan stays routing_matrix_premask '\n"
    "                 '(the student side of plan distillation). Needs the Sinkhorn router, --sinkhorn_lambda_b, '\n"
    "                 '--no_routing_adaptive_topp and no other routing mask or visual-mask marginal, no null centroid, no '\n"
    "                 '--routing_hard; gamma at the smallest epsilon >= 1. None (default) = off.')\n")

# 3) router
rep("models/semantic_router.py",
    "import torch.nn.functional as F\n",
    "import torch.nn.functional as F\n\nfrom .sparse_ot import sparse_uot_plan\n")
rep("models/semantic_router.py",
    "        free_part_mask:   Optional[torch.Tensor] = None,  # [M] bool (a-2)\n"
    "    ) -> Dict[str, torch.Tensor]:\n"
    "        # ---- shape sanity ------------------------------------------------\n",
    "        free_part_mask:   Optional[torch.Tensor] = None,  # [M] bool (a-2)\n"
    "        sparse_ot_gamma:  Optional[float] = None,         # (2026-10-29, addendum SOT)\n"
    "    ) -> Dict[str, torch.Tensor]:\n"
    "        # ---- shape sanity ------------------------------------------------\n")
rep("models/semantic_router.py",
    "        P_premask = P\n",
    "        P_premask = P\n"
    "\n"
    "        # ---- 4d') (2026-10-29, addendum SOT) quadratic-regularised UOT plan -----\n"
    "        # Replaces the entropic plan downstream (pooling, ot_cost, routing_matrix) and takes the place of the routing\n"
    "        # masks, which it refuses; same kernel cost and marginals. The entropic plan stays routing_matrix_premask.\n"
    "        sparse_ot_resid = None\n"
    "        if sparse_ot_gamma is not None:\n"
    "            _bad = [n for n, v in ((\"topk_per_patch\", topk_per_patch), (\"topp_per_patch\", topp_per_patch),\n"
    "                                   (\"ambiguity_topk_threshold\", ambiguity_topk_threshold),\n"
    "                                   (\"adaptive_topp_min\", adaptive_topp_min), (\"adaptive_topp_max\", adaptive_topp_max),\n"
    "                                   (\"codebook_choice_capacity\", codebook_choice_capacity),\n"
    "                                   (\"free_part_mask\", free_part_mask)) if v is not None]\n"
    "            _bad += [n for n, v in ((\"perplexity_topk\", perplexity_topk),\n"
    "                                    (\"specificity_weighted_marginal\", specificity_weighted_marginal),\n"
    "                                    (\"centered_consensus_mask\", centered_consensus_mask),\n"
    "                                    (\"hard_visual_mask\", hard_visual_mask)) if v]\n"
    "            if _bad or uot_lambda_b is None or not float(sparse_ot_gamma) > 0.0:\n"
    "                raise ValueError(\n"
    "                    \"sparse_ot_gamma needs gamma > 0, uot_lambda_b and none of \" + \", \".join(_bad or [\"(ok)\"])\n"
    "                    + f\" (gamma {sparse_ot_gamma}, uot_lambda_b {uot_lambda_b})\"\n"
    "                )\n"
    "            P, _, _, sparse_ot_resid = sparse_uot_plan(\n"
    "                kernel_cost, a, b, float(sparse_ot_gamma), uot_lambda_a, uot_lambda_b,\n"
    "            )                                                                  # [B, N, M], exact zeros\n")
rep("models/semantic_router.py",
    "            \"visual_consensus_fallback\": visual_consensus_fallback,\n"
    "        }\n",
    "            \"visual_consensus_fallback\": visual_consensus_fallback,\n"
    "            \"sparse_ot_col_residual\": sparse_ot_resid,  # [B] float64 or None (addendum SOT)\n"
    "        }\n")

# 4) model
rep("model_siglip2.py",
    "        self.sinkhorn_lambda_a      = getattr(args, \"sinkhorn_lambda_a\",      None)\n",
    "        self.sinkhorn_lambda_a      = getattr(args, \"sinkhorn_lambda_a\",      None)\n"
    "        # (2026-10-29, addendum SOT) sparse (quadratic) UOT plan downstream, gamma = this x the current epsilon.\n"
    "        _sot = getattr(args, \"routing_sparse_ot_gamma_per_eps\", None)\n"
    "        self.routing_sparse_ot_gamma_per_eps = None if _sot is None else float(_sot)\n")
rep("model_siglip2.py",
    "            if self.sinkhorn_lambda_b is not None:\n"
    "                router_kwargs[\"uot_lambda_b\"]     = float(self.sinkhorn_lambda_b)\n"
    "        elif self.router_type == \"attention\":\n",
    "            if self.sinkhorn_lambda_b is not None:\n"
    "                router_kwargs[\"uot_lambda_b\"]     = float(self.sinkhorn_lambda_b)\n"
    "            if self.routing_sparse_ot_gamma_per_eps is not None:\n"
    "                # (2026-10-29, addendum SOT) gamma follows the epsilon schedule; the router refuses masks with it.\n"
    "                _eps_g = cur_eps if cur_eps is not None else float(self.router.epsilon)\n"
    "                router_kwargs[\"sparse_ot_gamma\"] = self.routing_sparse_ot_gamma_per_eps * float(_eps_g)\n"
    "        elif self.router_type == \"attention\":\n")
rep("model_siglip2.py",
    "            _kw[\"part_mask\"] = None\n"
    "            free_plan_premask = self.router(**_kw)[\"routing_matrix_premask\"]",
    "            _kw[\"part_mask\"] = None\n"
    "            _kw.pop(\"sparse_ot_gamma\", None)        # (addendum SOT) the student reads the entropic premask only\n"
    "            free_plan_premask = self.router(**_kw)[\"routing_matrix_premask\"]")
rep("model_siglip2.py",
    "                _gkw[\"text_part_tokens\"] = cached_text_part_raw[:, 1:1 + NUM_LOCAL_PARTS].to(clip_dense_keys.dtype)\n",
    "                _gkw[\"text_part_tokens\"] = cached_text_part_raw[:, 1:1 + NUM_LOCAL_PARTS].to(clip_dense_keys.dtype)\n"
    "                _gkw.pop(\"sparse_ot_gamma\", None)   # (addendum SOT) premask only\n")

# 5) validator (start of _validate_routing_space_args)
rep("train_siglip2.py",
    "    space = str(getattr(args, \"routing_space\", \"adapted\") or \"adapted\")\n"
    "    lam = float(getattr(args, \"lambda_ground_distill\", 0.0) or 0.0)\n"
    "    if bool(getattr(args, \"routing_plan_detach_pool\", False)):\n",
    "    space = str(getattr(args, \"routing_space\", \"adapted\") or \"adapted\")\n"
    "    lam = float(getattr(args, \"lambda_ground_distill\", 0.0) or 0.0)\n"
    "    _sot = getattr(args, \"routing_sparse_ot_gamma_per_eps\", None)\n"
    "    if _sot is not None:\n"
    "        # (2026-10-29, addendum SOT) the sparse plan replaces the routing mask; the solver covers relaxed slot marginals\n"
    "        # and gamma >= 0.5 (checked to machine precision for gamma >= 10; here gamma at the smallest epsilon >= 1).\n"
    "        sot = []\n"
    "        if not float(_sot) > 0.0:\n"
    "            sot.append(\"--routing_sparse_ot_gamma_per_eps must be > 0\")\n"
    "        if str(getattr(args, \"router_type\", \"sinkhorn\")) != \"sinkhorn\":\n"
    "            sot.append(\"--routing_sparse_ot_gamma_per_eps needs --router_type sinkhorn\")\n"
    "        if bool(getattr(args, \"routing_adaptive_topp\", False)) and not bool(getattr(args, \"no_routing_adaptive_topp\", False)):\n"
    "            sot.append(\"--routing_sparse_ot_gamma_per_eps replaces the top-p mask: add --no_routing_adaptive_topp\")\n"
    "        for flag in (\"routing_topk\", \"routing_topp\"):\n"
    "            if getattr(args, flag, None) is not None:\n"
    "                sot.append(f\"--routing_sparse_ot_gamma_per_eps does not combine with --{flag}\")\n"
    "        for flag in (\"routing_ambiguity_topk\", \"routing_perplexity_topk\", \"routing_codebook_choice\",\n"
    "                     \"routing_specificity_marginal\", \"routing_centered_consensus_mask\",\n"
    "                     \"routing_cls_verified_consensus_mask\", \"use_null_centroid\", \"routing_hard\"):\n"
    "            if bool(getattr(args, flag, False)):\n"
    "                sot.append(f\"--routing_sparse_ot_gamma_per_eps does not combine with --{flag}\")\n"
    "        if getattr(args, \"sinkhorn_lambda_b\", None) is None:\n"
    "            sot.append(\"--routing_sparse_ot_gamma_per_eps needs --sinkhorn_lambda_b (relaxed slot marginal)\")\n"
    "        _ei, _ef = getattr(args, \"sinkhorn_epsilon_init\", None), getattr(args, \"sinkhorn_epsilon_final\", None)\n"
    "        _eps_min = min(float(_ei), float(_ef)) if (_ei is not None and _ef is not None) \\\n"
    "            else float(getattr(args, \"sinkhorn_temperature\", 0.05))\n"
    "        if float(_sot) > 0.0 and float(_sot) * _eps_min < 1.0:\n"
    "            sot.append(f\"--routing_sparse_ot_gamma_per_eps x the smallest epsilon ({float(_sot) * _eps_min:g}) must be >= 1\")\n"
    "        if sot:\n"
    "            raise ValueError(\"; \".join(sot))\n"
    "    if bool(getattr(args, \"routing_plan_detach_pool\", False)):\n")
print("applied to", T)
