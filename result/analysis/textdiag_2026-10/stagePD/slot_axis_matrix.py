"""Stage PD addendum N (axis-permutation control): the full slot x axis specificity matrix from the UNCHANGED A3 v2 S2 scorer.

The A3 reading pairs slot m with axis m: for the pairs sharing an axis-m element it computes each slot's lift and
R(m) = log(lift of slot m / mean lift of the other slots). Here, for every axis j and every slot m, the same lifts give
R[m, j] = log(lift of slot m / mean lift of the other three slots) on the same bootstrap rows, so the diagonal equals the A3
per-axis R exactly (positive control, checked in the output) and the off-diagonal cells say where axis j's sharing lives.
Written under codeword / codon -> "lexical" -> "matrix": rows = slots 1..4, columns = axes (S2 order). Usage: the arguments of
a3_v2_s2.py (--caption_file, --reference_text_cache, --result_dir, --out, --boot ...).
"""
import os, sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, TD); sys.path.insert(0, os.path.join(TD, "stageS2"))
import torch  # noqa: E402
import model_siglip2 as MS  # noqa: E402,F401  (worktree model first)
import a3_v2 as A  # noqa: E402

assert MS.__file__.startswith("/home/yschoi/gdna_textdiag/"), MS.__file__


class MReader(A.Reader):
    def reading(self, same_list, rules, rule_name):
        out = super().reading(same_list, rules, rule_name)
        if rule_name != "lexical":
            return out
        M = len(same_list); mat = []; ci = []
        for j in range(M):
            ax = A.AXES[j + 1]
            L, n = self.lifts(same_list, rules[ax][rule_name])
            col, col_ci = [], []
            for m in range(M):
                if L is None:
                    col.append(None); col_ci.append(None); continue
                others = torch.stack([L[:, k] for k in range(M) if k != m], 1).mean(1)
                R = torch.log(L[:, m].clamp_min(1e-9) / others.clamp_min(1e-9))
                col.append(round(float(R[0]), 4))
                col_ci.append([round(float(torch.quantile(R[1:], .025)), 4), round(float(torch.quantile(R[1:], .975)), 4)] if R.shape[0] > 1 else None)
            mat.append(col); ci.append(col_ci)
        # rows = slots, columns = axes
        out["matrix"] = {"axes": list(A.AXES[1:M + 1]), "R_slot_by_axis": [[mat[j][m] for j in range(M)] for m in range(M)],
                         "ci95_slot_by_axis": [[ci[j][m] for j in range(M)] for m in range(M)]}
        diag_ok = all(out["per_axis"][A.AXES[j + 1]] is None or abs(out["per_axis"][A.AXES[j + 1]]["R"] - mat[j][j]) < 1e-4 for j in range(M))
        out["matrix"]["diagonal_equals_A3_R"] = bool(diag_ok)
        return out


A.Reader = MReader


if __name__ == "__main__":
    # addendum P (2026-10-20): optional --slot2 secondary|condition|list selects the A3 table (default secondary = a3_v2_s2, unchanged)
    _mode = "secondary"
    if "--slot2" in sys.argv:
        _k = sys.argv.index("--slot2"); _mode = sys.argv[_k + 1]; del sys.argv[_k:_k + 2]
    if _mode == "secondary":
        import a3_v2_s2 as W
    elif _mode == "condition":
        import a3_v2_s2c as W
    elif _mode == "list":
        import a3_v2_s2l as W
    elif _mode == "v6c":                     # stageV6 (2026-10-22): axes_v6 caches, NUS / Flickr
        import a3_v2_v6c as W
    elif _mode == "v6o":                     # stageV6 (2026-10-22): axes_v6 COCO caches (C1 / C2)
        import a3_v2_v6o as W
    else:
        raise SystemExit(f"unknown --slot2 {_mode}")
    W.main()
