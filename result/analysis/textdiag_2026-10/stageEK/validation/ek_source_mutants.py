import os, shutil, subprocess, sys
WT, MU, PY = "/home/yschoi/gdna_textdiag", sys.argv[1], sys.argv[2]
MUT = {
 "M1_sign": ("loss_siglip2.py", "lg = -d2 / (2.0 * float(tau) * zn * s)", "lg = d2 / (2.0 * float(tau) * zn * s)"),
 "M2_no_token_scale": ("loss_siglip2.py", "lg = -d2 / (2.0 * float(tau) * zn * s)", "lg = -d2 / (2.0 * float(tau) * s)"),
 "M3_entropy_weight_ignored": ("loss_siglip2.py", "loss = self.dna_entropy_weight * loss_entropy + self.eta_base_balance * loss_base_balance",
                               "loss = loss_entropy + self.eta_base_balance * loss_base_balance"),
 "M4_euclid_branch_dead": ("loss_siglip2.py", 'if self.text_code_kl_geometry == "euclidean":\n                # (2026-12-08', 'if self.text_code_kl_geometry == "euclid":\n                # (2026-12-08'),
 "M5_validator_not_called": ("train_siglip2.py", "    _validate_ek_args(args)                              # (2026-12-08, stage EK)\n", ""),
 "M6_scale_over_all_codewords": ("loss_siglip2.py", "            cn2 = cn2[active]\n", "            pass\n"),
 "M7_no_row_shift": ("loss_siglip2.py", "return lg - sel.max(dim=1, keepdim=True).values.detach()", "return lg"),
 "M8_no_finite_check": ("loss_siglip2.py", "if not bool(torch.isfinite(sel).all()):", "if False:"),
}
# (v3, 18:1x) C0 = an unmutated copy built the same way; it must pass (rc 0), so a copy-environment failure cannot count as detection.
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
        new = src.replace(a, b)
        with open(os.path.join(d, f), "w") as fh:
            fh.write(new)
        assert open(os.path.join(d, f)).read() != open(os.path.join(WT, f)).read()
    p = subprocess.run([PY, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", os.path.join(MU, "bt_" + name),
                        "tests/test_stage_ek.py"], cwd=d, capture_output=True, text=True, timeout=900,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "GDNA_NUM_SEMANTIC_PARTS": "5", "PYTHONPATH": d})
    last = [l for l in p.stdout.splitlines() if " passed" in l or " failed" in l or "error" in l][-1:]
    res[name] = (p.returncode, last)
    print(name, "rc", p.returncode, last, flush=True)
ctrl = res.pop("C0_control_unmutated")
print("CONTROL", "PASS" if ctrl[0] == 0 else "FAIL", ctrl)
print("DETECTED", sum(1 for v in res.values() if v[0] == 1), "/", len(res))
sys.exit(0 if ctrl[0] == 0 and all(v[0] == 1 for v in res.values()) else 1)
