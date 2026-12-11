"""stageWD/make_mutants_v2.py -- (2026-11-25 follow-up) mutant COPIES of wdiag.py under mutants_v2/<name>/; the real wdiag.py is never
edited. Each mutant disables one whole condition by exact, counted source replacements."""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "wdiag.py")).read()
GATES = [('def require_finite_tensor(what, t):\n    """W and the total loss (and any scalar) must be finite."""\n',
          'def require_finite_tensor(what, t):\n    """W and the total loss (and any scalar) must be finite."""\n    return\n'),
         ('def require_finite_grads(what, names, grads):\n    """every gradient tensor must be finite (NaN != 0 would otherwise count a NaN gradient as \'reached\')."""\n',
          'def require_finite_grads(what, names, grads):\n    """every gradient tensor must be finite (NaN != 0 would otherwise count a NaN gradient as \'reached\')."""\n    return\n'),
         ('def require_finite_stats(obj, path="readings"):\n    """every number in the readings must be finite; the only allowed string is NA (with an explicit reason elsewhere)."""\n',
          'def require_finite_stats(obj, path="readings"):\n    """every number in the readings must be finite; the only allowed string is NA (with an explicit reason elsewhere)."""\n    return\n')]
MUT = {
    "M1_W_detached": [('    lamW = lam * W\n', '    lamW = lam * W.detach()\n')],
    "M2_val_row": [('        rows = bat["trainset_index_batches"][b]\n',
                    '        rows = bat["trainset_index_batches"][b][:-1] + [int(build_trainset(args)[2][0])]\n')],
    "M3_plain_view1": [('              cached_visual_tokens_raw=batch["cached_visual_tokens_aug0"].to(device),\n'
                        '              cached_visual_global=batch["cached_visual_global_aug0"].to(device),\n',
                        '              cached_visual_tokens_raw=batch["cached_visual_tokens_raw"].to(device),\n'
                        '              cached_visual_global=batch["cached_visual_global"].to(device),\n')],
    "M4_finite_checks_removed": GATES,
    "M5_allow_nan_true": [('        json.dump(obj, f, indent=1, allow_nan=False, **kw)\n', '        json.dump(obj, f, indent=1, allow_nan=True, **kw)\n')],
    "M6_args_diffs_ignored": [('                and not args_diffs\n', '                and True\n')],
    "M7_rows_in_opt_ignored": [('                and rows_in_opt_train is True)\n', '                and True)\n')],
}
for name, reps in MUT.items():
    s = SRC
    for a, b in reps:
        n = s.count(a)
        assert n == 1, (name, n, a[:60])
        s = s.replace(a, b)
    d = os.path.join(HERE, "mutants_v2", name); os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "wdiag.py"), "w").write(s)
    print(name, hashlib.sha256(s.encode()).hexdigest()[:16])
