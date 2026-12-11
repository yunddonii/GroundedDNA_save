"""LRM table + pre-registered verdict (PREREGISTRATION_LRM.md section 3-4; written before any LRM result). Reads log.csv rows only.
  table_lrm.py --cells_check out/cells/cells_check.json --out_dir out/table
Needs cells_check.json pass. For each arm x dataset x endpoint (P = COCO e044 / NUS e009 / Flickr e009; L = e059) and seed 42 / 43 / 44:
Delta = arm - CUR-B at the same epoch for eval_mAP_at_R, eval_unique_code_ratio, eval_dead_code_ratio_mean (report-only:
eval_duplicate_rate, eval_mean_per_codebook_unique_ratio, eval_mean_base_normalized_entropy).
D1 mean dmAP >= -.008; D2 not all three dmAP < 0; D3 mean dunique >= -.05; D4 mean ddead <= +.05; "no harm" iff D1-D4.
Any missing / non-finite input (value or computed mean) -> that cell NOT ESTABLISHED (never a pass).
Arm verdict per endpoint: "removal supported" iff "no harm" on all three datasets; otherwise "not supported" (or NOT ESTABLISHED if a
cell is). Writes TABLE_LRM.json / TABLE_LRM.md (refuses to overwrite)."""
import argparse
import csv
import importlib.util
import json
import math
import os
import sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
P = {"coco": 44, "nus": 9, "flickr": 9}
L = 59
MAIN = ["eval_mAP_at_R", "eval_unique_code_ratio", "eval_dead_code_ratio_mean"]
REPORT = ["eval_duplicate_rate", "eval_mean_per_codebook_unique_ratio", "eval_mean_base_normalized_entropy"]
SHORT = {"eval_mAP_at_R": "mAP@R", "eval_unique_code_ratio": "unique", "eval_dead_code_ratio_mean": "dead",
         "eval_duplicate_rate": "dup", "eval_mean_per_codebook_unique_ratio": "cb_unique", "eval_mean_base_normalized_entropy": "base_H"}


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C = _mod("check_lrm_for_table", os.path.join(TD, "stageLRM", "check_lrm.py"))
G = C.G


def fin(x):
    return isinstance(x, float) and math.isfinite(x)


def row(run, epoch):
    with open(os.path.join(run, "log.csv"), newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("epoch") == str(epoch)]
    if len(rows) != 1:
        raise ValueError(f"{run}: {len(rows)} rows for epoch {epoch}")
    out = {}
    for k in MAIN + REPORT:
        try:
            out[k] = float(rows[0][k])
        except (KeyError, TypeError, ValueError):
            out[k] = None
    return out


def cell(arm, ds, ep):
    per, est, why = {}, True, []
    for s in G.SEEDS:
        a = row(C.run_dirs(ds, G.arm_tag(ds, arm, s))[0][0], ep)
        b = row(C.curb_dir(ds, s), ep)
        per[s] = {"arm": a, "curb": b, "delta": {k: (a[k] - b[k]) if fin(a[k]) and fin(b[k]) else None for k in MAIN + REPORT}}
        for k in MAIN:
            if not (fin(a[k]) and fin(b[k]) and fin(per[s]["delta"][k])):
                est = False
                why.append(f"s{s} {k} missing or non-finite")
    mean = {}
    for k in MAIN + REPORT:
        v = [per[s]["delta"][k] for s in G.SEEDS]
        m = sum(v) / 3 if all(fin(x) for x in v) else None
        mean[k] = m if m is not None and fin(m) else None
        if k in MAIN and mean[k] is None:
            est = False
            why.append(f"mean delta {k} non-finite")
    d = {}
    if est:
        dm = [per[s]["delta"]["eval_mAP_at_R"] for s in G.SEEDS]
        d["D1 mean dmAP >= -.008"] = mean["eval_mAP_at_R"] >= -0.008
        d["D2 not all three dmAP < 0"] = not all(x < 0 for x in dm)
        d["D3 mean dunique >= -.05"] = mean["eval_unique_code_ratio"] >= -0.05
        d["D4 mean ddead <= +.05"] = mean["eval_dead_code_ratio_mean"] <= 0.05
    status = "NOT ESTABLISHED" if not est else ("no harm" if all(d.values()) else "harm")
    return {"arm": arm, "dataset": ds, "epoch": ep, "per_seed": per, "mean_delta": mean, "rules": d, "status": status, "why": why}


def verdict(cells):
    st = [c["status"] for c in cells]
    if any(s == "NOT ESTABLISHED" for s in st):
        return "NOT ESTABLISHED"
    return "removal supported" if all(s == "no harm" for s in st) else "not supported"


def f3(x, sign=True):
    return "NA" if x is None else (f"{x:+.4f}" if sign else f"{x:.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells_check", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out_dir):
        print(f"{a.out_dir} exists; refusing")
        return 2
    cc = json.load(open(a.cells_check))
    if cc.get("mode") != "cells" or cc.get("pass") is not True:
        print("cells_check is not a passing cells check; refusing")
        return 3
    res = {}
    for name, eps in (("P", P), ("L", {ds: L for ds in P})):
        for arm in G.ARMS:
            cs = [cell(arm, ds, eps[ds]) for ds in P]
            res[f"{arm}@{name}"] = {"cells": cs, "verdict": verdict(cs)}
    os.makedirs(a.out_dir)
    json.dump({"prereg": "stageLRM/PREREGISTRATION_LRM.md", "results": res}, open(os.path.join(a.out_dir, "TABLE_LRM.json"), "x"), indent=1)
    md = ["# LRM table (Delta = arm - CUR-B, paired by seed; validation split, trainer in-run eval; not a significance test)", ""]
    for key, v in res.items():
        md += [f"## {key}: **{v['verdict']}**", "",
               "| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | CUR-B mAP / unique / dead (mean) | D1 D2 D3 D4 | status |",
               "|---|---|---|---|---|---|---|---|---|"]
        for c in v["cells"]:
            dm = "/".join(f3(c["per_seed"][s]["delta"]["eval_mAP_at_R"]) for s in G.SEEDS)
            base = []
            for k in MAIN:
                xs = [c["per_seed"][s]["curb"][k] for s in G.SEEDS]
                base.append(f3(sum(xs) / 3, False) if all(fin(x) for x in xs) else "NA")
            rules = " ".join("T" if x else "F" for x in c["rules"].values()) if c["rules"] else "NA"
            md.append(f"| {c['dataset']} | e{c['epoch']:03d} | {dm} | {f3(c['mean_delta']['eval_mAP_at_R'])} | "
                      f"{f3(c['mean_delta']['eval_unique_code_ratio'])} | {f3(c['mean_delta']['eval_dead_code_ratio_mean'])} | "
                      f"{' / '.join(base)} | {rules} | {c['status']} |")
        md.append("")
        md.append("Report-only mean deltas: " + "; ".join(
            f"{c['dataset']} " + ", ".join(f"{SHORT[k]} {f3(c['mean_delta'][k])}" for k in REPORT) for c in v["cells"]))
        md.append("")
    open(os.path.join(a.out_dir, "TABLE_LRM.md"), "x").write("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
