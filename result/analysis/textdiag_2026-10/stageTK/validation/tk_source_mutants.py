"""(2026-12-09, stage TK) source mutant battery for tests/test_stage_tk.py. Each mutant edits ONE condition in a fresh copy of the
worktree sources (never the shared tree); C0 is an unmutated copy built the same way and must pass, so a copy-environment failure
cannot count as detection. A mutant counts as detected only if pytest exits 1 (test failures), not 2+ (collection / usage errors).
Usage: python tk_source_mutants.py <empty scratch dir> <python>"""
import os, shutil, subprocess, sys
WT, MU, PY = "/home/yschoi/gdna_textdiag", sys.argv[1], sys.argv[2]
R, M, T = "models/semantic_router.py", "model_siglip2.py", "train_siglip2.py"
MUT = {
 "M1_ceil_not_round": (R, "k = torch.floor(torch.exp(ent) + 0.5).clamp(1, M).long()", "k = torch.ceil(torch.exp(ent)).clamp(1, M).long()"),
 "M2_ties_to_higher_index": (R, "_, idx = torch.sort(q, dim=-1, descending=True, stable=True)",
                             "_, idx = torch.sort(q + 1e-7 * torch.arange(M, device=q.device), dim=-1, descending=True, stable=True)"),
 "M3_no_mass_restore": (R, "P_new = torch.where(live, P_masked / row_sum * target_row_sum, P)", "P_new = torch.where(live, P_masked, P)"),
 "M4_floor_rows_masked": (R, "live = r > mass_floor", "live = r > -1.0"),
 "M5_no_finite_check": (R, "if not bool(torch.isfinite(P).all()):\n        raise ValueError(\"entropy_adaptive_topk: non-finite",
                        "if False:\n        raise ValueError(\"entropy_adaptive_topk: non-finite"),
 "M6_no_negative_check": (R, "if bool((P < 0).any()):", "if False:"),
 "M7_entropy_replaced_by_min_entropy": (R, "ent = -(q * q.clamp_min(1e-12).log()).sum(dim=-1)", "ent = -(q.max(dim=-1).values.clamp_min(1e-12).log())"),
 "M8_router_refusal_dead": (R, "            if _eatk_bad:\n", "            if False:\n"),
 "M9_router_block_dead": (R, "        if entropy_adaptive_topk:\n            P, _ = entropy_adaptive_topk_mask(P, target_row_sum)",
                          "        if False:\n            P, _ = entropy_adaptive_topk_mask(P, target_row_sum)"),
 "M10_model_kwarg_not_passed": (M, "                router_kwargs[\"entropy_adaptive_topk\"] = True\n", "                pass\n"),
 "M11_model_topp_refusal_dead": (M, "            if self.routing_entropy_adaptive_topk:\n                if self.routing_adaptive_topp:",
                                 "            if self.routing_entropy_adaptive_topk:\n                if False:"),
 "M12_model_router_type_check_dead": (M, "if self.routing_entropy_adaptive_topk and self.router_type != \"sinkhorn\":", "if False:"),
 "M13_validator_not_called": (T, "    _validate_entropy_topk_args(args)                    # (2026-12-09, stage TK)\n", ""),
 "M14_validator_topp_check_dead": (T, "    if bool(getattr(args, \"routing_adaptive_topp\", False)) and not bool(getattr(args, \"no_routing_adaptive_topp\", False)):\n        problems.append(\"--routing_entropy_adaptive_topk replaces",
                                   "    if False:\n        problems.append(\"--routing_entropy_adaptive_topk replaces"),
 "M15_postmask_not_accepted": (T, "                or bool(getattr(args, \"routing_entropy_adaptive_topk\", False))):     # (2026-12-09, stage TK)",
                               "                or False):"),
 # (v2, after supervision groundeddna-20 12-09) the pre-fix denominator: clamp of the retained mass at 1e-12
 "M16_prefix_clamped_denominator": (R, "    row_sum = torch.where(live, kept, torch.ones_like(kept))",
                                    "    row_sum = kept.clamp_min(1e-12)"),
}
MUT = {"C0_control_unmutated": None, **MUT}
res = {}
for name, spec in MUT.items():
    d = os.path.join(MU, name)
    os.makedirs(d)
    for x in os.listdir(WT):
        if x.endswith(".py"):
            shutil.copy2(os.path.join(WT, x), d)
    for sub in ("models", "dna_utils", "tests"):
        shutil.copytree(os.path.join(WT, sub), os.path.join(d, sub), ignore=shutil.ignore_patterns("__pycache__"))
    if spec is not None:
        f, a, b = spec
        src = open(os.path.join(d, f)).read()
        assert src.count(a) == 1, (name, src.count(a))
        with open(os.path.join(d, f), "w") as fh:
            fh.write(src.replace(a, b))
        assert open(os.path.join(d, f)).read() != open(os.path.join(WT, f)).read()
    p = subprocess.run([PY, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", os.path.join(MU, "bt_" + name),
                        "tests/test_stage_tk.py"], cwd=d, capture_output=True, text=True, timeout=900,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "GDNA_NUM_SEMANTIC_PARTS": "5", "PYTHONPATH": d})
    last = [l for l in p.stdout.splitlines() if " passed" in l or " failed" in l or "error" in l][-1:]
    res[name] = (p.returncode, last)
    print(name, "rc", p.returncode, last, flush=True)
ctrl = res.pop("C0_control_unmutated")
print("CONTROL", "PASS" if ctrl[0] == 0 else "FAIL", ctrl)
print("DETECTED", sum(1 for v in res.values() if v[0] == 1), "/", len(res))
sys.exit(0 if ctrl[0] == 0 and all(v[0] == 1 for v in res.values()) else 1)
