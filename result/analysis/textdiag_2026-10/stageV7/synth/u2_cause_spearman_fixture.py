"""Fixture for u2_cause_diag.spearman (2026-11-14, supervision audit item A): ties and joint permutations.
Usage: u2_cause_spearman_fixture.py PATH_TO_u2_cause_diag_source   (exit 0 = all pass, 1 = any fail)"""
import sys, importlib.machinery, importlib.util
import torch
ld = importlib.machinery.SourceFileLoader("u2cd_under_test", sys.argv[1]); sp = importlib.util.spec_from_loader(ld.name, ld)
M = importlib.util.module_from_spec(sp); ld.exec_module(M)
T = lambda v: torch.tensor(v, dtype=torch.float64)
ok = True
def check(name, got, want):
    global ok; good = abs(got - want) < 1e-9; ok &= good; print(("PASS " if good else "FAIL ") + name, round(got, 6), "want", round(want, 6))
c, s = T([0, 0, 0, 1]), T([1, 2, 3, 4])
check("ties [0,0,0,1] vs [1,2,3,4]", M.spearman(c, s), 0.6 ** 0.5)                       # ranks 2,2,2,4 vs 1,2,3,4 -> sqrt(3/5)
for perm in ([3, 0, 1, 2], [1, 3, 0, 2], [2, 1, 3, 0]):
    check(f"joint permutation {perm}", M.spearman(c[perm], s[perm]), 0.6 ** 0.5)
check("no ties [1,2,3,4] vs [1,3,2,4]", M.spearman(T([1, 2, 3, 4]), T([1, 3, 2, 4])), 0.8)
check("all tied counts -> 0", M.spearman(T([5, 5, 5, 5]), s), 0.0)
print("FIXTURE", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
