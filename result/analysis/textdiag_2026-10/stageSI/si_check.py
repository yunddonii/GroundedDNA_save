"""stageSI/si_check.py -- gates G1-G3 and rule A20 of PREREGISTRATION_SI.md; writes out/SI_TABLE.json and out/SI_TABLE.md."""
import csv
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
TD = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TD, "stageCJ"))
import importlib.util  # noqa: E402
_s = importlib.util.spec_from_file_location("check_cj", os.path.join(TD, "stageCJ", "check_cj.py"))
CJ = importlib.util.module_from_spec(_s); _s.loader.exec_module(CJ)

PLAN_EP = {"coco": (4, 44, 59), "nus": (4, 9, 59), "flickr": (4, 9, 59)}
P_EP = {"coco": 44, "nus": 9, "flickr": 9}
ROLES = ("teacher", "student", "deploy")


def log_row(run, ep):
    rows = [r for r in csv.DictReader(open(os.path.join(run, "log.csv"))) if r["epoch"] == str(ep)]
    assert len(rows) == 1, (run, ep, len(rows))
    return rows[0]


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def main():
    fails, notes = [], []
    res = {"plan": {}, "codes": {}}
    # ---- plan
    for ds, eps in PLAN_EP.items():
        for e in eps:
            p = os.path.join(OUT, f"plan_{ds}_s42_e{e:03d}.json")
            if not os.path.isfile(p):
                fails.append(f"missing {p}"); continue
            d = json.load(open(p))
            assert sorted(d["roles"]) == sorted(ROLES), d["roles"].keys()
            row = {}
            for r in ROLES:
                rr = d["roles"][r]
                if not rr["ref_vs_half"]["rel_l1_pre_mean"] <= 1e-9 or not rr["ref_vs_half"]["rel_l1_pre_max"] <= 1e-9:
                    fails.append(f"G2 {ds} e{e} {r}: ref vs half {rr['ref_vs_half']['rel_l1_pre_max']}")
                for n, v in rr["by_iters"].items():
                    for k, x in v.items():
                        if not finite(x):
                            fails.append(f"G3 non-finite {ds} e{e} {r} n{n} {k}")
                b = rr["by_iters"]["20"]
                row[r] = {"eps": [x[1] for x in d["epsilon_overrides_seen"] if x[0] == r],
                          "n20_rel_l1_pre_mean": b["rel_l1_pre_mean"], "n20_rel_l1_pre_max": b["rel_l1_pre_max"],
                          "n20_mask_set_changed": b["mask_set_changed_patch_frac"], "n20_top1_changed": b["top1_changed_patch_frac"],
                          "n20_token_1mcos_max": b["token_1mcos_max"], "n20_ot_rel_mean": b["ot_rel_mean"],
                          "n10_rel_l1_pre_mean": rr["by_iters"]["10"]["rel_l1_pre_mean"],
                          "n10_mask_set_changed": rr["by_iters"]["10"]["mask_set_changed_patch_frac"],
                          "n50_rel_l1_pre_mean": rr["by_iters"]["50"]["rel_l1_pre_mean"],
                          "a20": bool(b["mask_set_changed_patch_frac"] <= .001 and b["top1_changed_patch_frac"] <= .001
                                      and b["token_1mcos_max"] <= 1e-6)}
            res["plan"][f"{ds}_e{e:03d}"] = row
    # ---- codes
    for ds in ("coco", "nus", "flickr"):
        for s in (42, 43, 44):
            run = CJ.bu0_dir(ds, s)
            for tag, e in (("P", P_EP[ds]), ("L", 59)):
                od = os.path.join(OUT, f"codes_{ds}_s{s}_{tag}")
                sp = os.path.join(od, "summary.json")
                if not os.path.isfile(sp):
                    fails.append(f"missing {sp}"); continue
                sm = json.load(open(sp))
                lr = log_row(run, e)
                c20 = sm["by_iters"]["20"]
                for k in ("eval_mAP_at_R", "eval_unique_code_ratio", "eval_dead_code_ratio_mean"):
                    if not abs(c20[k] - float(lr[k])) <= 1e-9:
                        fails.append(f"G1 {ds} s{s} {tag} {k}: {c20[k]} vs log {lr[k]}")
                z20 = np.load(os.path.join(od, "codes_n20.npz"))
                row = {}
                for n in ("10", "50", "200"):
                    z = np.load(os.path.join(od, f"codes_n{n}.npz"))
                    cw = np.concatenate([(z["val_cb"] != z20["val_cb"]).any(1), (z["db_cb"] != z20["db_cb"]).any(1)])
                    dn = np.concatenate([(z["val_base"] != z20["val_base"]).any(1), (z["db_base"] != z20["db_base"]).any(1)])
                    cn = sm["by_iters"][n]
                    row[n] = {"cw_changed_share": float(cw.mean()), "dna_changed_share": float(dn.mean()),
                              "d_mAP_at_R": cn["eval_mAP_at_R"] - c20["eval_mAP_at_R"],
                              "d_unique": cn["eval_unique_code_ratio"] - c20["eval_unique_code_ratio"],
                              "d_dead": cn["eval_dead_code_ratio_mean"] - c20["eval_dead_code_ratio_mean"]}
                r200 = row["200"]
                row["a20"] = bool(r200["cw_changed_share"] <= .001 and abs(r200["d_mAP_at_R"]) <= .001 and abs(r200["d_unique"]) <= .002)
                row["n20"] = c20
                res["codes"][f"{ds}_s{s}_{tag}"] = row
    a20_plan = all(v["a20"] for row in res["plan"].values() for v in row.values())
    a20_codes = all(v["a20"] for v in res["codes"].values())
    complete = len(res["plan"]) == 9 and len(res["codes"]) == 18
    res.update(gates_fail=fails, complete=complete,
               verdict=("NOT ESTABLISHED" if (fails or not complete) else ("A20 holds" if (a20_plan and a20_codes) else "A20 fails")),
               a20_plan=a20_plan, a20_codes=a20_codes)
    with open(os.path.join(OUT, "SI_TABLE.json"), "w") as f:
        json.dump(res, f, indent=1, allow_nan=False)
    L = ["# SI table (BU0; generated by si_check.py)", "", f"verdict: **{res['verdict']}** (plan {a20_plan}, codes {a20_codes}); gate failures: {len(fails)}", ""]
    L += ["## plan, seed 42, n = 20 vs 2000-iteration reference", "",
          "| ckpt | role | eps | rel L1 pre mean / max | mask set changed | top-1 changed | token 1-cos max | W rel | n10 rel L1 / mask | n50 rel L1 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, row in res["plan"].items():
        for r, v in row.items():
            L.append(f"| {k} | {r} | {v['eps']} | {v['n20_rel_l1_pre_mean']:.2e} / {v['n20_rel_l1_pre_max']:.2e} | {v['n20_mask_set_changed']:.4f} | "
                     f"{v['n20_top1_changed']:.4f} | {v['n20_token_1mcos_max']:.1e} | {v['n20_ot_rel_mean']:.1e} | "
                     f"{v['n10_rel_l1_pre_mean']:.1e} / {v['n10_mask_set_changed']:.4f} | {v['n50_rel_l1_pre_mean']:.1e} |")
    L += ["", "## codes (deployment), n vs 20; val + opt-train DB", "",
          "| ckpt | n20 mAP@R | n | codeword changed | DNA changed | d mAP@R | d unique | d dead |", "|---|---|---|---|---|---|---|---|"]
    for k, row in res["codes"].items():
        for n in ("10", "50", "200"):
            v = row[n]
            L.append(f"| {k} | {row['n20']['eval_mAP_at_R']:.4f} | {n} | {v['cw_changed_share']:.4f} | {v['dna_changed_share']:.4f} | "
                     f"{v['d_mAP_at_R']:+.4f} | {v['d_unique']:+.4f} | {v['d_dead']:+.4f} |")
    if fails:
        L += ["", "## gate failures", ""] + [f"- {x}" for x in fails]
    open(os.path.join(OUT, "SI_TABLE.md"), "w").write("\n".join(L) + "\n")
    print(res["verdict"], "fails", len(fails))
    return 0 if not fails and complete else 1


if __name__ == "__main__":
    sys.exit(main())
