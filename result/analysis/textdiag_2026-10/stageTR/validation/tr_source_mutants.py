"""(2026-12-09, stage TR) source mutant battery for tests/test_stage_tr.py (derived from stageTK/validation/tk_source_mutants.py). Each mutant edits ONE condition in a fresh copy of the
worktree sources (never the shared tree); C0 is an unmutated copy built the same way and must pass, so a copy-environment failure
cannot count as detection. A mutant counts as detected only if pytest exits 1 (test failures), not 2+ (collection / usage errors).
Usage: python tr_source_mutants.py <empty scratch dir> <python>"""
import os, shutil, subprocess, sys
WT, MU, PY = "/home/yschoi/gdna_textdiag", sys.argv[1], sys.argv[2]
R, M, T = "models/semantic_router.py", "model_siglip2.py", "train_siglip2.py"
MUT = {
 "T1_no_normalization": (R, "tau_signal = ((1.0 - p_max) / (1.0 - 1.0 / M)).clamp(0.0, 1.0)", "tau_signal = (1.0 - p_max).clamp(0.0, 1.0)"),
 "T2_wrong_range": (R, "tau_signal = ((1.0 - p_max) / (1.0 - 1.0 / M)).clamp(0.0, 1.0)", "tau_signal = ((1.0 - p_max) / (1.0 - 1.0 / (M + 1))).clamp(0.0, 1.0)"),
 "T3_router_window_missing_check_dead": (R, "            if adaptive_topp_min is None or adaptive_topp_max is None:\n                raise ValueError(\"adaptive_topp_full_range needs",
                                         "            if False:\n                raise ValueError(\"adaptive_topp_full_range needs"),
 "T4_router_invalid_window_check_dead": (R, "            if not 0.0 < float(adaptive_topp_min) <= float(adaptive_topp_max) < 1.0:", "            if False:"),
 "T5_router_entropy_refusal_dead": (R, "            if adaptive_topp_use_entropy:\n                raise ValueError(\"adaptive_topp_full_range applies",
                                    "            if False:\n                raise ValueError(\"adaptive_topp_full_range applies"),
 "T6_model_kwarg_not_passed": (M, "                    router_kwargs[\"adaptive_topp_full_range\"] = True\n", "                    pass\n"),
 "T7_model_kwarg_always_passed": (M, "                if self.routing_adaptive_topp_full_range:                     # (2026-12-09, stage TR)\n",
                                  "                if True:\n"),
 "T8_model_mask_check_dead": (M, "            if not self.routing_adaptive_topp:\n                raise ValueError(\"--routing_adaptive_topp_full_range needs the active",
                              "            if False:\n                raise ValueError(\"--routing_adaptive_topp_full_range needs the active"),
 "T9_model_entropy_check_dead": (M, "            if self.routing_adaptive_topp_entropy:\n                raise ValueError(\"--routing_adaptive_topp_full_range applies",
                                 "            if False:\n                raise ValueError(\"--routing_adaptive_topp_full_range applies"),
 "T10_model_router_type_check_dead": (M, "            if self.router_type != \"sinkhorn\":\n                raise ValueError(\"--routing_adaptive_topp_full_range needs --router_type",
                                      "            if False:\n                raise ValueError(\"--routing_adaptive_topp_full_range needs --router_type"),
 "T11_diag_not_emitted": (M, "        if routing_fraction_all_slots is not None:", "        if False:"),
 "T12_diag_wrong_threshold": (M, "(routing_effective_k >= float(local_routing_matrix.shape[-1]))", "(routing_effective_k >= 3.0)"),
 "T13_validator_not_called": (T, "    _validate_topp_range_args(args)                      # (2026-12-09, stage TR)\n", ""),
 "T14_validator_mask_check_dead": (T, "    if not bool(getattr(args, \"routing_adaptive_topp\", False)) or bool(getattr(args, \"no_routing_adaptive_topp\", False)):",
                                   "    if False:"),
 "T15_validator_window_check_dead": (T, "    if not 0.0 < lo <= hi < 1.0:", "    if False:"),
 "T16_validator_entropy_dead": (T, "    if bool(getattr(args, \"routing_adaptive_topp_entropy\", False)):\n        problems.append(\"--routing_adaptive_topp_full_range applies",
                                "    if False:\n        problems.append(\"--routing_adaptive_topp_full_range applies"),
 "T17_validator_combo_dead": (T, "        if bool(getattr(args, flag, False)):\n            problems.append(f\"--routing_adaptive_topp_full_range does not combine",
                              "        if False:\n            problems.append(f\"--routing_adaptive_topp_full_range does not combine"),
 "T18_validator_sot_dead": (T, "    if getattr(args, \"routing_sparse_ot_gamma_per_eps\", None) is not None:\n        problems.append(\"--routing_adaptive_topp_full_range",
                            "    if False:\n        problems.append(\"--routing_adaptive_topp_full_range"),
 "T19_log_key_missing": (T, "        keys.append('routing_fraction_all_slots')", "        pass"),
 "T20_validator_router_type_dead": (T, "        problems.append(\"--routing_adaptive_topp_full_range needs --router_type sinkhorn\")",
                                    "        pass"),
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
                        "tests/test_stage_tr.py"], cwd=d, capture_output=True, text=True, timeout=900,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "GDNA_NUM_SEMANTIC_PARTS": "5", "PYTHONPATH": d})
    last = [l for l in p.stdout.splitlines() if " passed" in l or " failed" in l or "error" in l][-1:]
    res[name] = (p.returncode, last)
    print(name, "rc", p.returncode, last, flush=True)
ctrl = res.pop("C0_control_unmutated")
print("CONTROL", "PASS" if ctrl[0] == 0 else "FAIL", ctrl)
print("DETECTED", sum(1 for v in res.values() if v[0] == 1), "/", len(res))
sys.exit(0 if ctrl[0] == 0 and all(v[0] == 1 for v in res.values()) else 1)
